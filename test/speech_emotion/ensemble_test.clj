(ns speech-emotion.ensemble-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.core :as core]
            [speech-emotion.ensemble :refer :all]))

(facts "about models"
       (map #(% #'core/model) models) => [:mlp :cnn])

(facts "about cv-results"
       (with-redefs [core/with-vectors (partial map inc)
                     core/validate (fn [recordings] [recordings [core/hidden]])]
         (cv-results [1 2] {#'core/hidden 5}) => [2 3 5]))

(facts "about average-results"
       (let [result (fn [path p] {:path path :actual :neutral :probabilities p})
             results (average-results [(result "a" [0.6 0.4]) (result "b" [0.9 0.1])
                                       (result "a" [0.1 0.9]) (result "b" [0.7 0.3])])]
         (map :path results)                  => ["a" "b"]
         (map :predicted results)             => [:calm :neutral]
         (first (:probabilities (first results))) => (roughly 0.35 1e-9)))

(facts "about development"
       (with-redefs [core/load-dataset (fn [_] [{:actor 1 :speech? true} {:actor 1 :speech? false}
                                                {:actor 23 :speech? true}])]
         (development "folder") => [{:actor 1 :speech? true}]))

(facts "about accuracies"
       (let [result (fn [path p] {:path path :actual :neutral :probabilities p
                                  :predicted (if (> (first p) 0.5) :neutral :calm)})]
         (accuracies [[(result "a" [0.9 0.1]) (result "a" [0.4 0.6])]
                      [(result "a" [0.1 0.9])]])
         => {:one-network [0.5 0.0] :averaged-seeds [1.0 0.0] :both-models 0.0}))

(facts "about final-test"
       (with-redefs [core/with-vectors identity
                     core/prepare identity
                     core/seeds [1 2]
                     core/network-results (fn [seed groups] {:test [[seed (:test groups)]]})]
         (final-test [{:actor 1} {:actor 21} {:actor 23}] {}) => [[1 [{:actor 23}]]
                                                                  [2 [{:actor 23}]]]))