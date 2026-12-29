(ns speech-emotion.few-sentences
  "Accuracy when a voice is barely known."
  (:require [speech-emotion.analysis :as analysis]
            [speech-emotion.core :as core]
            [speech-emotion.crema-d :as crema-d]
            [speech-emotion.ensemble :as ensemble])
  (:import (org.bytedeco.ffmpeg.global avutil)))

(def models
  "Both networks, the slow one once."
  (assoc-in ensemble/models [1 #'core/seeds] [42]))

(def sentence-counts
  "Known sentences of one speaker."
  [1 4 8])

(def weights
  "Sentences the average voice counts as."
  [0 2 4 8 32])

(def shared
  "What all sentences of a short video share."
  {"mixed" :actor
   "same"  (juxt :actor :emotion)})

(defn grouped
  "Clips that share something, in random small groups."
  [n shared-key recordings]
  (mapcat #(partition-all n (core/shuffled %)) (vals (group-by shared-key recordings))))

(defn variants
  "Clips scaled as if in short videos."
  [recordings shared-key]
  (let [rs (core/with-rows recordings)
        voices (core/voices rs)]
    (vec (for [n sentence-counts
               group (grouped n shared-key rs)
               :let [voice (analysis/feature-stats (mapcat :rows group))
                     others (vals (dissoc voices (:actor (first group))))
                     average (analysis/average-voice others)]
               weight weights
               :let [stats (analysis/blend (count group) weight voice average)]
               r group]
           (assoc (core/scaled r stats) :path [n weight (:path r)])))))

(defn results
  "One model's results, full and few sentences."
  [recordings shared-key settings]
  (with-redefs-fn settings
    #(vec (apply concat (core/cross-validate core/folds :actor
                                             (core/with-vectors recordings)
                                             (variants recordings shared-key))))))

(defn joint-results
  "The first network's results, both datasets."
  [recordings shared-key]
  (with-redefs-fn (first crema-d/models)
    #(let [without-images (partial map (fn [r] (dissoc r :log-mel)))
           extracted (crema-d/extract recordings without-images)]
       (vec (apply concat (core/cross-validate crema-d/joint-folds :actor
                                               (crema-d/balance (core/with-vectors extracted))
                                               (variants extracted shared-key)))))))

(defn setting
  "Sentences and weight of a result, or :all."
  [{:keys [path]}]
  (if (vector? path) (pop path) :all))

(defn table
  "Accuracies for each setting."
  [results]
  (let [parts (map #(group-by setting %) results)]
    (into {} (for [k (keys (first parts))]
               [k (ensemble/accuracies (map #(% k) parts))]))))

(defn report!
  "Prints and saves accuracies."
  [title results]
  (let [accuracies (table results)]
    (spit "few-results.edn" (prn-str title accuracies) :append true)
    (println title)
    (run! println (sort-by (comp str key) accuracies))))

(defn -main
  [folder emotions & [crema-folder]]
  (avutil/av_log_set_level avutil/AV_LOG_ERROR)
  (let [recordings (ensemble/development folder)
        shared-key (shared emotions)]
    (if crema-folder
      (let [both (concat recordings (crema-d/load-crema crema-folder))
            groups (group-by crema-d/crema? (joint-results both shared-key))]
        (report! (str "RAVDESS " emotions) [(groups false)])
        (report! (str "CREMA-D " emotions) [(groups true)]))
      (let [extracted (core/extract-all recordings (core/progress-counter))]
        (report! emotions (mapv #(results extracted shared-key %) models)))))
  (shutdown-agents))