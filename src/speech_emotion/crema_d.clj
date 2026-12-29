(ns speech-emotion.crema-d
  "Training on RAVDESS and CREMA-D together."
  (:require [speech-emotion.analysis :as analysis]
            [speech-emotion.core :as core]
            [speech-emotion.ensemble :as ensemble])
  (:import (org.bytedeco.ffmpeg.global avutil)))

(defn load-crema
  "Labels and paths of usable clips."
  [folder]
  (->> (core/wav-files folder)
       (map #(assoc (analysis/parse-crema-name (.getName %)) :path (.getPath %)))
       (filter :usable?)))

(def joint-folds
  "RAVDESS pairs with CREMA-D actors added."
  (map-indexed (fn [i pair] (concat pair (range (+ 1001 i) 1092 (count core/folds))))
               core/folds))

(defn crema?
  "Is the actor from CREMA-D?"
  [{:keys [actor]}]
  (> actor 1000))

(def models
  "Both networks, for more recordings."
  (mapv merge ensemble/models [{#'core/max-epochs 150}
                               {#'core/max-epochs 20 #'core/seeds [42]}]))

(defn filters-to-8k
  "Mel filters that end at 8 kHz."
  [n]
  (analysis/mel-filterbank n analysis/fft-size 48000 8000))

(defn extract
  "Network inputs up to 8 kHz, by actor."
  [recordings & [scale]]
  (with-redefs [analysis/filterbank (filters-to-8k analysis/mel-count)
                analysis/image-filterbank (filters-to-8k analysis/image-mels)]
    (let [progress (core/progress-counter)]
      (vec (mapcat #((or scale core/with-vectors) (core/extract-all % progress))
                   (vals (group-by :actor recordings)))))))

(defn balance
  "Repeats the emotions CREMA-D lacks."
  [recordings]
  (mapcat #(repeat (if (#{:calm :surprised} (:emotion %)) 8 1) %) recordings))

(defn joint-results
  "One model's test results, both datasets."
  [recordings settings]
  (with-redefs-fn settings
    #(->> (balance (extract recordings))
          (core/cross-validate joint-folds :actor)
          (mapcat (fn [results] (map first (vals (group-by :path results)))))
          vec)))

(defn -main
  [ravdess-folder crema-folder]
  (avutil/av_log_set_level avutil/AV_LOG_ERROR)
  (let [recordings (concat (ensemble/development ravdess-folder) (load-crema crema-folder))
        results (mapv #(joint-results recordings %) models)]
    (spit "crema-predictions.edn" (prn-str results))
    (println "RAVDESS:" (ensemble/accuracies (map #(remove crema? %) results)))
    (println "CREMA-D:" (ensemble/accuracies (map #(filter crema? %) results))))
  (shutdown-agents))