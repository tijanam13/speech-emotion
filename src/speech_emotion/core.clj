(ns speech-emotion.core
  "Speech emotion recognition.
   Step 1: loading the RAVDESS dataset, reading labels and basic audio properties."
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

(defn parse-file-name
  "Extracts labels (emotion, intensity, actor...) from a RAVDESS file name."
  [file-name]
  (let [without-extension (str/replace file-name #"\.wav$" "")
        [_ vocal-channel emotion intensity statement repetition actor]
        (str/split without-extension #"-")
        actor-number (Integer/parseInt actor)]
    {:emotion    (get emotions emotion)
     :intensity  (get intensities intensity)
     :statement  (if (= statement "01")
                   "Kids are talking by the door"
                   "Dogs are sitting by the door")
     :repetition (Integer/parseInt repetition)
     :actor      actor-number
     :gender     (if (odd? actor-number) :male :female)
     :speech?    (= vocal-channel "01")}))



(defn wav-files
  "Returns all .wav files in a folder and its subfolders (Actor_01, Actor_02...)."
  [folder]
  (filter (fn [f]
            (and (.isFile f)
                 (str/ends-with? (.getName f) ".wav")))
          (file-seq (io/file folder))))

(defn load-dataset
  "Returns one map per recording, with its labels and file path."
  [folder]
  (map (fn [f]
         (assoc (parse-file-name (.getName f))
           :path (.getPath f)))
       (wav-files folder)))



(defn audio-info
  "Basic information about a recording: sample rate, channels, duration."
  [path]
  (let [file-format  (AudioSystem/getAudioFileFormat (io/file path))
        audio-format (.getFormat file-format)
        sample-rate  (.getSampleRate audio-format)]
    {:sample-rate      sample-rate
     :channels         (.getChannels audio-format)
     :bits-per-sample  (.getSampleSizeInBits audio-format)
     :duration-seconds (/ (.getFrameLength file-format) sample-rate)}))

(defn load-samples
  "Loads audio as an array of numbers between -1.0 and 1.0 (first channel only).
   Works for 16-bit PCM WAV files, like the ones in RAVDESS.
   This array is the input for the next step: computing MFCCs."
  [path]
  (with-open [stream (AudioSystem/getAudioInputStream (io/file path))]
    (let [fmt          (.getFormat stream)
          channels     (.getChannels fmt)
          audio-bytes  (.readAllBytes stream)
          buffer       (.order (ByteBuffer/wrap audio-bytes)
                               (if (.isBigEndian fmt)
                                 ByteOrder/BIG_ENDIAN
                                 ByteOrder/LITTLE_ENDIAN))
          step         (* 2 channels)
          sample-count (quot (count audio-bytes) step)]
      (when (not= 16 (.getSampleSizeInBits fmt))
        (throw (ex-info "Only 16-bit WAV files are supported" {:path path})))
      (double-array
        (map (fn [i] (/ (.getShort buffer (int (* i step))) 32768.0))
             (range sample-count))))))

(defn loudness
  "Average loudness (RMS): square root of the mean of squared samples.
   The first, simplest voice feature."
  [samples]
  (let [n (count samples)]
    (if (zero? n)
      0.0
      (Math/sqrt (/ (reduce + (map (fn [x] (* x x)) samples))
                    n)))))



(defn -main
  [& args]
  (let [folder  (or (first args) "ravdess")
        dataset (filter :speech? (load-dataset folder))]
    (println "Folder:" folder)
    (println "Speech recordings found:" (count dataset))
    (if (empty? dataset)
      (println "No recordings found. Check the path to the unzipped RAVDESS dataset.")
      (let [first-recording (first dataset)]
        (println "Recordings per emotion:" (frequencies (map :emotion dataset)))
        (println "Example recording:" first-recording)
        (println "Audio info:" (audio-info (:path first-recording)))
        (println "Loudness:" (loudness (load-samples (:path first-recording))))))))



(comment
  (def folder "C:/Users/Tijana/Desktop/Ravdess")

  (def dataset (load-dataset folder))
  (count dataset)
  (first dataset)
  (frequencies (map :emotion dataset))

  (audio-info (:path (first dataset)))

  (def samples (load-samples (:path (first dataset))))
  (count samples)
  (loudness samples)

  (defn average-loudness [emotion]
    (let [recordings (take 20 (filter #(= emotion (:emotion %)) dataset))]
      (/ (reduce + (map #(loudness (load-samples (:path %))) recordings))
         (count recordings))))

  (average-loudness :angry)
  (average-loudness :sad)
  )
