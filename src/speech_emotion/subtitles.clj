(ns speech-emotion.subtitles
  "Emotion subtitles in SRT format."
  (:require [clojure.string :as str]
            [speech-emotion.analysis :as analysis]))

(def window-seconds
  "Length of sound for one guess."
  3)

(def min-confidence
  "Below this the emotion is unknown."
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
  (let [i (apply max-key probabilities (range (count probabilities)))]
    {:emotion    (analysis/index->emotion i)
     :confidence (probabilities i)}))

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
  "Emotion and percent, or a question mark."
  [{:keys [emotion confidence]}]
  (if (< confidence min-confidence)
    "?"
    (str (name emotion) " " (Math/round (* 100.0 confidence)) "%")))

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