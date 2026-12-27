(ns speech-emotion.grid-search
  "Grid search over network settings."
  (:require [speech-emotion.core :as core]))

(def experiments
  "Hidden layer sizes and weight decay."
  (for [hidden [8 16 32 64 128 256]
        weight-decay [0.0 1.0]]
    {#'core/model         :mlp
     #'core/learning-rate 0.01
     #'core/max-epochs    100
     #'core/seeds         [42 7 2026]
     #'core/smoothing     0.1
     #'core/hidden        hidden
     #'core/weight-decay  weight-decay}))

(defn try-settings
  "Runs one experiment, nil if it fails."
  [folder settings]
  (println "\n=== Settings:" settings)
  (System/gc)
  (try
    (with-redefs-fn settings #(core/run folder))
    (catch Exception e
      (println "Failed:" (ex-message e)))))

(defn -main
  [folder]
  (let [results (mapv #(try-settings folder %) experiments)]
    (println "\n=== Grid search finished")
    (doseq [result results]
      (println (select-keys result [:model :hidden :smoothing :weight-decay :cv-accuracy]))))
  (shutdown-agents))