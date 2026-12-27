(ns speech-emotion.grid-search
  "Grid search over network settings."
  (:require [speech-emotion.core :as core]))

(def experiments
  "Label smoothing and weight decay."
  (map (partial zipmap [#'core/model #'core/learning-rate #'core/max-epochs
                        #'core/seeds #'core/smoothing #'core/weight-decay])
       [[:mlp 0.01 100 [42 7 2026] 0.0 0.0]
        [:mlp 0.01 100 [42 7 2026] 0.0 1.0]
        [:mlp 0.01 100 [42 7 2026] 0.1 0.0]
        [:mlp 0.01 100 [42 7 2026] 0.1 1.0]
        [:cnn 0.001 40 [42] 0.1 0.5]]))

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
      (println (select-keys result [:model :smoothing :weight-decay :cv-accuracy]))))
  (shutdown-agents))