(ns speech-emotion.grid-search-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.core :as core]
            [speech-emotion.grid-search :refer :all]))

(facts "about experiments"
       (count (distinct experiments)) => 2)

(facts "about best-settings"
       (best-settings [:a :b :c] [{:cv-accuracy 0.4} {:cv-accuracy 0.6} nil]) => :b)

(facts "about try-settings"
       (with-redefs [core/run (fn [folder] [folder core/model core/seeds core/max-epochs])]
         (try-settings "x" [1] {#'core/max-epochs 5}) => ["x" :cnn [1] 5])
       (with-redefs [core/run (fn [_] (throw (ex-info "broken" {})))]
         (try-settings "x" [1] {}) => nil))