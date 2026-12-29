(ns speech-emotion.final-model
  "Trains, saves and uses the subtitle networks."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [speech-emotion.analysis :as analysis]
            [speech-emotion.core :as core]
            [speech-emotion.crema-d :as crema-d]
            [speech-emotion.ensemble :as ensemble]
            [speech-emotion.network :as network]
            [speech-emotion.onnx :as onnx]
            [speech-emotion.subtitles :as subtitles])
  (:import (org.bytedeco.ffmpeg.global avutil)))

(def models
  "Both networks, epochs from cross-validation."
  (mapv merge crema-d/models [{#'core/max-epochs 70}
                              {#'core/max-epochs 16 #'core/seeds [42 7 2026]}]))

(def folder
  "Where trained networks are saved."
  "model")

(defn weights-file
  "Path of one trained network."
  [seed]
  (str folder "/" (name core/model) "-" seed ".onnx"))

(def scale-file
  "Mean and std of the training features."
  (str folder "/scale.edn"))

(defn voice-file
  "Path of the average training voice."
  []
  (str folder "/voice-" (name core/model) ".edn"))

(def voice-weight
  "Sentences the average voice counts as."
  2)

(defn blended-vectors
  "Inputs scaled by the speaker and the average."
  [recordings]
  (let [rs (core/with-rows recordings)
        voice (analysis/feature-stats (mapcat :rows rs))
        average (edn/read-string (slurp (voice-file)))
        stats (analysis/blend (count rs) voice-weight voice average)]
    (mapv #(core/scaled % stats) rs)))

(defn export!
  "Saves a trained network as an ONNX file."
  [network inputs path]
  (let [[shape steps] (if (= core/model :cnn)
                        [[1 1 analysis/image-frames analysis/image-mels]
                         (onnx/cnn-steps network/channels)]
                        [[1 inputs] onnx/mlp-steps])]
    (with-open [file (io/output-stream path)]
      (.write file (onnx/model shape steps (network/weights network)
                               (count analysis/emotion-order))))))

(defn train-and-save!
  "Trains one model on all recordings."
  [recordings settings]
  (with-redefs-fn settings
    #(let [train (vec (crema-d/balance (crema-d/extract recordings)))
           {:keys [x y]} (:train (core/prepare {:train train}))
           voices (map (comp :voice first) (vals (group-by :actor train)))]
       (spit (voice-file) (pr-str (analysis/average-voice voices)))
       (when (= core/model :mlp)
         (spit scale-file (pr-str (analysis/feature-stats (map :vector train)))))
       (doseq [seed core/seeds
               :let [net (core/new-network seed (.size x 1))]]
         (network/train! net x y core/max-epochs core/learning-rate)
         (export! net (.size x 1) (weights-file seed))
         (println "Saved" (weights-file seed))))))

(defn model-probabilities
  "One model's probabilities, averaged over seeds."
  [recordings settings]
  (with-redefs-fn settings
    (fn []
      (let [vectors (map :vector (crema-d/extract recordings blended-vectors))
            scale (if (= core/model :mlp)
                    (partial analysis/normalize (edn/read-string (slurp scale-file)))
                    identity)
            rows (mapv scale vectors)]
        (apply mapv (comp analysis/mean-row vector)
               (map #(onnx/probabilities (weights-file %) rows) core/seeds))))))

(defn mean-probabilities
  "Both models' probabilities, averaged."
  [sounds]
  (let [recordings (map #(hash-map :actor 0 :samples %) sounds)]
    (apply map (comp analysis/mean-row vector) (map #(model-probabilities recordings %) models))))

(defn sentence-cues
  "Adds an emotion to each spoken sentence."
  [^doubles samples sentences]
  (let [ranges (subtitles/ranges (/ (alength samples) 48000.0) sentences)
        sounds (map (fn [[from to]]
                      (java.util.Arrays/copyOfRange samples (int (* 48000 from))
                                                    (int (* 48000 to))))
                    ranges)]
    (map (fn [sentence row] (merge sentence (subtitles/guess row)))
         sentences (mean-probabilities sounds))))

(defn sound-cues
  "Emotion cues for a whole sound."
  [^doubles samples]
  (let [parts (subtitles/windows 48000 samples)
        spoken (subtitles/spoken? (map #(analysis/rms % 0 (alength ^doubles %)) parts))
        speech (for [[part speech?] (map vector parts spoken) :when speech?] part)]
    (subtitles/emotion-cues (/ (alength samples) 48000.0) spoken (mean-probabilities speech))))

(defn -main
  [ravdess-folder crema-folder]
  (avutil/av_log_set_level avutil/AV_LOG_ERROR)
  (.mkdirs (io/file folder))
  (let [recordings (concat (ensemble/development ravdess-folder)
                           (crema-d/load-crema crema-folder))]
    (run! #(train-and-save! recordings %) models))
  (shutdown-agents))