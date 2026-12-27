(ns speech-emotion.grid-search
  "Grid search over CNN settings."
  (:require [speech-emotion.core :as core]))

(def experiments
  "Every combination of learning rate and augmentation."
  (for [augmentation [false true]
        learning-rate [0.001 0.003]]
    {#'core/augmentation  augmentation
     #'core/learning-rate learning-rate
     #'core/max-epochs    120}))

(defn try-settings
  "Runs one experiment, nil if it fails."
  [folder seeds settings]
  (println "\n=== Settings:" settings "seeds:" seeds)
  (System/gc)
  (try
    (with-redefs-fn (assoc settings #'core/model :cnn #'core/seeds seeds)
      #(core/run folder))
    (catch Exception e
      (println "Failed:" (ex-message e)))))

(defn best-settings
  "Settings with the highest cross-validation accuracy."
  [settings results]
  (first (apply max-key #(:cv-accuracy (second %) 0.0) (map vector settings results))))

(defn -main
  [folder]
  (let [results (mapv #(try-settings folder [42] %) experiments)
        best (best-settings experiments results)]
    (println "\n=== Best with one seed:" best)
    (try-settings folder [42 7 2026] best)
    (println "=== Grid search finished"))
  (shutdown-agents))