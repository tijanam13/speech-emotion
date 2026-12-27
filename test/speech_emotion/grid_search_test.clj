(ns speech-emotion.grid-search-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.core :as core]
            [speech-emotion.grid-search :refer :all]))

(facts "about experiments"
       (count (distinct experiments))                     => 5
       (frequencies (map #(% #'core/model) experiments)) => {:mlp 4 :cnn 1})

(facts "about try-settings"
       (with-redefs [core/run (fn [folder] [folder core/model core/smoothing])]
         (try-settings "x" {#'core/model :cnn #'core/smoothing 0.3}) => ["x" :cnn 0.3])
       (with-redefs [core/run (fn [_] (throw (ex-info "broken" {})))]
         (try-settings "x" {}) => nil))