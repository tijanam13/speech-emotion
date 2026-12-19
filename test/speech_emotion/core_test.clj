(ns speech-emotion.core-test
  (:require [clojure.string :as str]
            [midje.sweet :refer :all]
            [speech-emotion.core :refer :all]))

;; one real RAVDESS recording, copied into test-data
(def wav-path "test-data/03-01-05-01-01-01-01.wav")

(facts "about wav-files"
       (count (wav-files "test-data")) => 1)

(facts "about load-dataset"
       (let [recording (first (load-dataset "test-data"))]
         (:emotion recording) => :angry
         (:actor recording) => 1))

(facts "about audio-info"
       (let [info (audio-info wav-path)]
         (:sample-rate info) => 48000.0
         (:bits-per-sample info) => 16
         (:channels info) => 1))

(facts "about load-samples"
       (pos? (count (load-samples wav-path))) => true)

(facts "about extract-features"
       (let [recording (extract-features {:emotion :angry :path wav-path})]
         (:emotion recording) => :angry
         (count (:mfcc-mean recording)) => 13))

(facts "about extract-all"
       (let [progress (atom 0)
             recordings [{:emotion :angry :path wav-path}
                         {:emotion :sad :path wav-path}]]
         (map :emotion (extract-all recordings progress)) => [:angry :sad]
         @progress => 2))

(facts "about progress-counter"
       (let [progress (progress-counter)]
         (swap! progress inc)
         @progress => 1
         (str/includes? (with-out-str (reset! progress 100)) "Processed: 100")
         => true))

(facts "about network-results"
       (let [train [{:emotion      :sad :loudness 0.0 :zcr 0.0
                     :loudness-std 0.0 :zcr-std 0.0 :peak 0.0
                     :mfcc-mean    [0.0] :mfcc-std [0.0]}
                    {:emotion      :angry :loudness 1.0 :zcr 1.0
                     :loudness-std 1.0 :zcr-std 1.0 :peak 1.0
                     :mfcc-mean    [1.0] :mfcc-std [1.0]}]
             results (network-results train train)]
         (map :actual results) => [:sad :angry]
         (map :predicted results) => [:sad :angry]))

(facts "about run"
       (str/includes? (with-out-str (run "no-such-folder")) "No recordings found")
       => true)

(facts "about timed"
       (let [[result ms] (timed (fn [] (Thread/sleep 20) :done))]
         result => :done
         (>= ms 20) => true))

(facts "about save-results!"
       (let [file (java.io.File/createTempFile "results" ".edn")]
         (save-results! (.getPath file) {:run 1})
         (save-results! (.getPath file) {:run 2})
         (map read-string (str/split-lines (slurp file)))
         => [{:run 1} {:run 2}]))