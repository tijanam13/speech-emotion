(ns speech-emotion.ensemble
  "Both networks with averaged probabilities."
  (:require [speech-emotion.analysis :as analysis]
            [speech-emotion.core :as core]))

(def models
  "Best settings of both networks."
  [{#'core/model         :mlp
    #'core/learning-rate 0.01
    #'core/max-epochs    100
    #'core/seeds         [42 7 2026]
    #'core/smoothing     0.1
    #'core/hidden        64
    #'core/weight-decay  1.0}
   {#'core/model         :cnn
    #'core/learning-rate 0.001
    #'core/max-epochs    40
    #'core/seeds         [42 7 2026]
    #'core/smoothing     0.1
    #'core/weight-decay  0.5}])

(defn development
  "RAVDESS speech without the test actors."
  [folder]
  (->> (core/load-dataset folder)
       (filter :speech?)
       (remove (comp analysis/test-actors :actor))))

(defn cv-results
  "Every seed's test results together."
  [recordings settings]
  (with-redefs-fn settings
    #(vec (apply concat (core/validate (core/with-vectors recordings))))))

(defn average-results
  "One result per recording, probabilities averaged."
  [results]
  (for [same (vals (group-by :path results))
        :let [mean (analysis/mean-row (map :probabilities same))]]
    (assoc (first same) :probabilities mean :predicted (analysis/best-emotion mean))))

(defn final-test
  "Test actors' results, trained on the others."
  [recordings settings]
  (with-redefs-fn settings
    #(let [groups (core/prepare (analysis/split-by-actor (core/with-vectors recordings)))]
       (vec (mapcat (fn [seed] (:test (core/network-results seed groups))) core/seeds)))))

(defn accuracies
  "Accuracy of each model and of both."
  [results]
  (let [averaged (map average-results results)]
    {:one-network    (mapv analysis/accuracy results)
     :averaged-seeds (mapv analysis/accuracy averaged)
     :both-models    (analysis/accuracy (average-results (apply concat averaged)))}))

(defn -main
  [folder & [mode]]
  (with-redefs [core/mixed-actors (= mode "mixed")]
    (let [test? (= mode "test")
          recordings (if test?
                       (filter :speech? (core/load-dataset folder))
                       (development folder))
          extracted (core/extract-all recordings (core/progress-counter))
          results (mapv #((if test? final-test cv-results) extracted %) models)]
      (spit (str (or mode "cv") "-predictions.edn") (prn-str results))
      (println "Mode:" (or mode "cv") (accuracies results))))
  (shutdown-agents))