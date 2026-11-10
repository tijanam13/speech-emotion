(ns speech-emotion.core
  "Speech emotion recognition."
  (:require [clojure.java.io :as io]
            [clojure.string :as str])
  (:import (javax.sound.sampled AudioSystem)
           (java.nio ByteBuffer ByteOrder))
  (:gen-class))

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

;; dataset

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

(defn wav-files
  "All .wav files in a folder and its subfolders."
  [folder]
  (filter (fn [f]
            (and (.isFile f)
                 (str/ends-with? (.getName f) ".wav")))
          (file-seq (io/file folder))))

(defn load-dataset
  "One map per recording: labels and file path."
  [folder]
  (map (fn [f]
         (assoc (parse-file-name (.getName f))
           :path (.getPath f)))
       (wav-files folder)))

;; audio

(defn audio-info
  "Sample rate, channels, bits and duration of a WAV file."
  [path]
  (let [file-format (AudioSystem/getAudioFileFormat (io/file path))
        audio-format (.getFormat file-format)
        sample-rate (.getSampleRate audio-format)]
    {:sample-rate      sample-rate
     :channels         (.getChannels audio-format)
     :bits-per-sample  (.getSampleSizeInBits audio-format)
     :duration-seconds (/ (.getFrameLength file-format) sample-rate)}))

(defn samples-from-bytes
  "16-bit audio bytes to samples between -1.0 and 1.0 (first channel)."
  [audio-bytes channels big-endian?]
  (let [buffer (.order (ByteBuffer/wrap audio-bytes)
                       (if big-endian?
                         ByteOrder/BIG_ENDIAN
                         ByteOrder/LITTLE_ENDIAN))
        step (* 2 channels)]
    (double-array
      (map (fn [i] (/ (.getShort buffer (int (* i step))) 32768.0))
           (range (quot (count audio-bytes) step))))))

(defn load-samples
  "Samples of a 16-bit WAV file."
  [path]
  (with-open [stream (AudioSystem/getAudioInputStream (io/file path))]
    (let [fmt (.getFormat stream)]
      (when (not= 16 (.getSampleSizeInBits fmt))
        (throw (ex-info "Only 16-bit WAV files are supported" {:path path})))
      (samples-from-bytes (.readAllBytes stream)
                          (.getChannels fmt)
                          (.isBigEndian fmt)))))

;; features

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

(defn features
  "Loudness and zero-crossing rate of the samples."
  [samples]
  {:loudness (loudness samples)
   :zcr      (zero-crossing-rate samples)})

(defn extract-features
  "Emotion and features of one recording."
  [recording]
  (assoc (features (load-samples (:path recording)))
    :emotion (:emotion recording)))

;; train / test

(def test-actors #{23 24})

(defn test-actor?
  "Is the recording from a test actor?"
  [recording]
  (contains? test-actors (:actor recording)))

(defn split-by-actor
  "Splits recordings into :train and :test by actor."
  [dataset]
  {:train (remove test-actor? dataset)
   :test  (filter test-actor? dataset)})

;; classification (nearest centroid)

(defn average
  "Average of a list of numbers."
  [numbers]
  (/ (reduce + numbers) (count numbers)))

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

(defn -main
  [& args]
  (let [folder (or (first args) "ravdess")
        dataset (filter :speech? (load-dataset folder))]
    (println "Folder:" folder)
    (println "Speech recordings found:" (count dataset))
    (if (empty? dataset)
      (println "No recordings found. Check the path to the RAVDESS folder.")
      (let [split (split-by-actor dataset)
            train (map extract-features (:train split))
            test (map extract-features (:test split))
            results (evaluate train test)]
        (println "Train:" (count train) "Test:" (count test))
        (println "Accuracy:" (accuracy results))
        (println "Confusion matrix:" (confusion-matrix results))))))
