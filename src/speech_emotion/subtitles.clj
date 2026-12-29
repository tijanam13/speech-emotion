(ns speech-emotion.subtitles
  "Emotion subtitles in SRT format."
  (:require [clojure.string :as str]
            [speech-emotion.analysis :as analysis]))

(def window-seconds
  "Length of sound for one guess."
  3)

(def min-confidence
  "Below this the emotion gets a ?."
  0.4)

(defn windows
  "Overlapping 3 second parts, one per second."
  [^long rate ^doubles xs]
  (let [seconds (quot (alength xs) rate)]
    (mapv #(java.util.Arrays/copyOfRange
             xs (int (* % rate)) (int (min (alength xs) (* (+ % window-seconds) rate))))
          (range (max 1 (inc (- seconds window-seconds)))))))

(defn guess
  "Most probable emotion with its confidence."
  [probabilities]
  {:emotion    (analysis/best-emotion probabilities)
   :confidence (apply max probabilities)})

(defn cues
  "Each guess shown around its window's middle."
  [seconds guesses]
  (let [end (dec (count guesses))]
    (map-indexed (fn [i g]
                   (assoc g
                     :start (if (zero? i) 0 (inc i))
                     :end (if (= i end) seconds (+ i 2))))
                 guesses)))

(defn merge-cues
  "Joins neighbours with the same emotion."
  [cues]
  (map (fn [group]
         (assoc (first group)
           :end (:end (last group))
           :confidence (analysis/average (map :confidence group))))
       (partition-by :emotion cues)))

(defn label
  "Emotion, ? if unsure, percent, any words."
  [{:keys [emotion confidence words]}]
  (let [unsure (when (< confidence min-confidence) "?")
        text (str (name emotion) unsure " " (Math/round (* 100.0 confidence)) "%")]
    (if words
      (str "[" text "] " words)
      text)))

(defn wrap
  "Text in lines of limited length."
  [limit text]
  (reduce (fn [lines word]
            (let [longer (str (peek lines) " " word)]
              (if (and (seq lines) (<= (count longer) limit))
                (conj (pop lines) longer)
                (conj lines word))))
          []
          (str/split text #" ")))

(defn spoken?
  "Which parts are louder than silence?"
  [loudness]
  (let [limit (* 0.1 (apply max loudness))]
    (mapv #(> % limit) loudness)))

(defn emotion-cues
  "Joined cues, none where nobody speaks."
  [seconds spoken probabilities]
  (let [guesses (reductions (fn [[_ left] speech?]
                              (if speech?
                                [(guess (first left)) (rest left)]
                                [{:emotion nil :confidence 0} left]))
                            [nil probabilities]
                            spoken)]
    (filter :emotion (merge-cues (cues seconds (map first (rest guesses)))))))

(def margin
  "Seconds kept around a sentence."
  1)

(defn ranges
  "Each sentence's sound, without its neighbours."
  [seconds sentences]
  (let [middles (map #(/ (+ (:end %1) (:start %2)) 2.0) sentences (rest sentences))]
    (map (fn [{:keys [start end]} from to]
           [(max from (- start margin)) (min to (+ end margin))])
         sentences (cons 0 middles) (concat middles [seconds]))))

(defn text-at
  "Subtitle at a given second, or nil."
  [cues second]
  (some #(when (and (<= (:start %) second) (< second (:end %))) (label %)) cues))

(defn timestamp
  "Seconds as SRT time: 00:01:02,500."
  [seconds]
  (let [ms (Math/round (* 1000.0 seconds))]
    (format "%02d:%02d:%02d,%03d"
            (quot ms 3600000) (mod (quot ms 60000) 60) (mod (quot ms 1000) 60) (mod ms 1000))))

(defn srt
  "Numbered cues as SRT text."
  [cues]
  (str/join "\n" (map-indexed (fn [i cue]
                                (str (inc i) "\n"
                                     (timestamp (:start cue)) " --> " (timestamp (:end cue)) "\n"
                                     (label cue) "\n"))
                              cues)))