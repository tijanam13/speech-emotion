(ns speech-emotion.analysis
  "Labels, audio features and classifiers."
  (:require [clojure.string :as str])
  (:import (java.nio ByteBuffer ByteOrder)))

;; labels

(def emotions
  {"01" :neutral
   "02" :calm
   "03" :happy
   "04" :sad
   "05" :angry
   "06" :fearful
   "07" :disgust
   "08" :surprised})

(def intensities
  {"01" :normal
   "02" :strong})

(def statements
  {"01" "Kids are talking by the door"
   "02" "Dogs are sitting by the door"})

(def test-actors #{23 24})

(defn file-name-parts
  "Parts of a RAVDESS file name, without .wav."
  [file-name]
  (str/split (str/replace file-name #"\.wav$" "") #"-"))

(defn gender
  "Odd actors are male, even actors are female."
  [actor]
  (if (odd? actor) :male :female))

(defn parse-file-name
  "Labels from a RAVDESS file name."
  [file-name]
  (let [[_ vocal emotion intensity statement repetition actor]
        (file-name-parts file-name)
        actor (Integer/parseInt actor)]
    {:emotion    (get emotions emotion)
     :intensity  (get intensities intensity)
     :statement  (get statements statement)
     :repetition (Integer/parseInt repetition)
     :actor      actor
     :gender     (gender actor)
     :speech?    (= vocal "01")}))

(defn test-actor?
  "Is the recording from a test actor?"
  [recording]
  (contains? test-actors (:actor recording)))

(defn split-by-actor
  "Splits recordings into :train and :test by actor."
  [dataset]
  {:train (remove test-actor? dataset)
   :test  (filter test-actor? dataset)})

;; statistics

(defn average
  "Average of a list of numbers."
  [numbers]
  (/ (reduce + numbers) (count numbers)))

(defn std-dev
  "Standard deviation of numbers."
  [numbers]
  (let [m (average numbers)]
    (Math/sqrt (average (map (fn [x] (* (- x m) (- x m))) numbers)))))

(defn peak
  "Largest number, 0.0 if there are none."
  [numbers]
  (if (empty? numbers) 0.0 (apply max numbers)))

;; features

(def frame-size
  "Samples in one frame: 25 ms at 48 kHz."
  1200)

(def frame-step
  "Samples between frame starts: 10 ms at 48 kHz."
  480)

(defn samples-from-bytes
  "16-bit audio bytes to samples between -1.0 and 1.0 (first channel)."
  [audio-bytes channel-count big-endian]
  (let [buffer (.order (ByteBuffer/wrap audio-bytes)
                       (if big-endian
                         ByteOrder/BIG_ENDIAN
                         ByteOrder/LITTLE_ENDIAN))
        step (* 2 channel-count)]
    (double-array
      (map (fn [i] (/ (.getShort buffer (int (* i step))) 32768.0))
           (range (quot (count audio-bytes) step))))))

(defn loudness
  "RMS of the samples."
  [samples]
  (let [n (count samples)]
    (if (zero? n)
      0.0
      (Math/sqrt (/ (reduce + (map (fn [x] (* x x)) samples))
                    n)))))

(defn zero-crossing-rate
  "How often the signal changes sign."
  [samples]
  (let [pairs (partition 2 1 samples)
        changes (filter (fn [[a b]] (not= (pos? a) (pos? b))) pairs)]
    (if (empty? pairs)
      0.0
      (double (/ (count changes) (count pairs))))))

(defn frames
  "Overlapping frames of n samples, a new one every step samples."
  [n step samples]
  (let [fs (partition n step samples)]
    (if (empty? fs) [samples] fs)))

(defn features
  "Loudness and zcr, and how they change from frame to frame."
  [samples]
  (let [fs (frames frame-size frame-step samples)
        frame-loudness (map loudness fs)
        frame-zcr (map zero-crossing-rate fs)]
    {:loudness     (loudness samples)
     :zcr          (zero-crossing-rate samples)
     :loudness-std (std-dev frame-loudness)
     :zcr-std      (std-dev frame-zcr)
     :peak         (peak frame-loudness)}))

;; nearest centroid

(defn centroid
  "Average loudness and zcr of a group of recordings."
  [recordings]
  {:loudness (average (map :loudness recordings))
   :zcr      (average (map :zcr recordings))})

(defn centroids
  "One centroid per emotion."
  [recordings]
  (into {}
        (map (fn [emotion]
               [emotion
                (centroid (filter #(= emotion (:emotion %)) recordings))])
             (distinct (map :emotion recordings)))))

(defn distance
  "Distance between two recordings by their features."
  [a b]
  (Math/sqrt (+ (Math/pow (- (:loudness a) (:loudness b)) 2)
                (Math/pow (- (:zcr a) (:zcr b)) 2))))

(defn predict
  "Emotion whose centroid is closest to the recording."
  [emotion-centroids recording]
  (first (first (sort-by (fn [[_ c]] (distance recording c))
                         emotion-centroids))))

(defn evaluate
  "Actual and predicted emotion for each test recording."
  [train test]
  (let [emotion-centroids (centroids train)]
    (map (fn [recording]
           {:actual    (:emotion recording)
            :predicted (predict emotion-centroids recording)})
         test)))

;; results

(defn accuracy
  "Share of correct predictions."
  [results]
  (double (/ (count (filter #(= (:actual %) (:predicted %)) results))
             (count results))))

(defn confusion-matrix
  "How many times each actual emotion was predicted as each emotion."
  [results]
  (frequencies (map (fn [r] [(:actual r) (:predicted r)]) results)))

(defn emotion-accuracy
  "Accuracy for each emotion separately."
  [results]
  (into {}
        (map (fn [[emotion rs]] [emotion (accuracy rs)])
             (group-by :actual results))))

(defn summary
  "Main numbers of one run."
  [centroid-results network-results]
  {:centroid-accuracy   (accuracy centroid-results)
   :network-accuracy    (accuracy network-results)
   :network-per-emotion (emotion-accuracy network-results)})

;; network data

(def emotion-order
  [:neutral :calm :happy :sad :angry :fearful :disgust :surprised])

(defn emotion-index
  "Emotion to number 0-7."
  [emotion]
  (.indexOf emotion-order emotion))

(defn index->emotion
  "Number 0-7 to emotion."
  [index]
  (get emotion-order index))

(def feature-keys
  [:loudness :zcr :loudness-std :zcr-std :peak])

(defn feature-vector
  "Features as a vector."
  [recording]
  (mapv #(get recording %) feature-keys))

(defn feature-stats
  "Mean and std of each feature."
  [rows]
  (let [columns (apply map vector rows)]
    {:means (mapv average columns)
     :stds  (mapv std-dev columns)}))

(defn normalize
  "Scales features to mean 0, std 1."
  [stats row]
  (mapv (fn [x m s] (if (zero? s) 0.0 (/ (- x m) s)))
        row (:means stats) (:stds stats)))

(defn label-results
  "Pairs actual and predicted emotions."
  [actual predicted]
  (map (fn [a p] {:actual a :predicted p}) actual predicted))