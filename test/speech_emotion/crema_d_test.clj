(ns speech-emotion.crema-d-test
  (:require [clojure.java.io :as io]
            [midje.sweet :refer :all]
            [speech-emotion.analysis :as analysis]
            [speech-emotion.core :as core]
            [speech-emotion.crema-d :refer :all])
  (:import (java.nio.file Files)
           (java.nio.file.attribute FileAttribute)))

(facts "about load-crema"
       (let [folder (.toFile (Files/createTempDirectory "crema" (make-array FileAttribute 0)))]
         (doseq [file ["1001_DFA_ANG_XX.wav" "1076_MTI_SAD_XX.wav"]]
           (spit (io/file folder file) ""))
         (map (juxt :actor :emotion) (load-crema folder)) => [[1001 :angry]]))

(facts "about joint-folds"
       (sort (apply concat joint-folds)) => (concat (range 1 23) (range 1001 1092))
       (take 4 (first joint-folds))      => [1 2 1001 1012])

(facts "about crema?"
       (map crema? [{:actor 24} {:actor 1001}]) => [false true])

(facts "about extract"
       (with-redefs [core/extract-all (fn [recordings _]
                                        (map #(assoc % :filter (peek analysis/filterbank)
                                                       :image-filter (peek analysis/image-filterbank))
                                             recordings))
                     core/with-vectors (fn [recordings]
                                         (map #(assoc % :together (count recordings)) recordings))]
         (let [results (extract [{:actor 1} {:actor 2} {:actor 1}])
               {:keys [start weights]} (:filter (first results))
               image-filter (:image-filter (first results))]
           (map (juxt :actor :together) results)          => [[1 2] [1 2] [2 1]]
           (* (+ start (count weights)) (/ 48000 2048.0)) => (roughly 8000 24)
           (+ (:start image-filter) (count (:weights image-filter))) => (+ start (count weights)))))

(facts "about models"
       (map (juxt #(% #'core/model) #(% #'core/max-epochs) #(% #'core/seeds)) models)
       => [[:mlp 150 [42 7 2026]] [:cnn 20 [42]]])

(facts "about balance"
       (frequencies (map :emotion (balance [{:emotion :calm} {:emotion :sad}
                                            {:emotion :surprised}])))
       => {:calm 8 :sad 1 :surprised 8})

(facts "about joint-results"
       (with-redefs [extract identity
                     core/cross-validate (fn [folds fold-key recordings]
                                           [recordings [{:path [(= folds joint-folds) fold-key
                                                                core/hidden]}]])]
         (map :path (joint-results [{:emotion :calm :path "a"} {:emotion :sad :path "b"}]
                                   {#'core/hidden 5}))
         => ["a" "b" [true :actor 5]]))