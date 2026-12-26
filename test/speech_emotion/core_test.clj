(ns speech-emotion.core-test
  (:require [clojure.string :as str]
            [midje.sweet :refer :all]
            [speech-emotion.analysis :refer [accuracy]]
            [speech-emotion.core :refer :all]
            [speech-emotion.network :as network])
  (:import (java.io ByteArrayInputStream)
           (javax.sound.sampled AudioFileFormat$Type AudioFormat
                                AudioInputStream AudioSystem)))

;; one real RAVDESS recording, copied into test-data
(def wav-path "test-data/03-01-05-01-01-01-01.wav")

(facts "about wav-files"
       (count (wav-files "test-data")) => 1
       (count (wav-files "src"))       => 0)

(facts "about load-dataset"
       (let [recording (first (load-dataset "test-data"))]
         (:emotion recording) => :angry
         (:actor recording)   => 1))

(defn write-wav!
  "Short silent WAV file, returns its path."
  [rate bits]
  (let [file (java.io.File/createTempFile "sound" ".wav")
        fmt (AudioFormat. rate bits 1 true false)
        bytes (ByteArrayInputStream. (byte-array 8))]
    (AudioSystem/write (AudioInputStream. bytes fmt (quot 64 bits)) AudioFileFormat$Type/WAVE file)
    (.getPath file)))

(facts "about load-samples"
       (pos? (count (load-samples wav-path))) => true
       (vec (load-samples (write-wav! 48000 16))) => [0.0 0.0 0.0 0.0]
       (load-samples (write-wav! 16000 16)) => (throws clojure.lang.ExceptionInfo)
       (load-samples (write-wav! 48000 24)) => (throws clojure.lang.ExceptionInfo))

(facts "about extract-features"
       (let [recording (extract-features {:emotion :angry :actor 1 :path wav-path})]
         (:emotion recording)           => :angry
         (:actor recording)             => 1
         (count (:mfcc-mean recording))  => 13
         (:path recording)               => wav-path
         (count (:mfcc-parts recording)) => 39
         (pos? (:pitch-mean recording))  => true))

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
         (with-out-str (reset! progress 99)) => ""
         (str/includes? (with-out-str (reset! progress 100)) "Processed: 100")
         => true))

(facts "about best-epoch"
       (best-epoch [3.0 1.0 2.0]) => 2)

(facts "about with-vectors"
       (let [recording (fn [actor x]
                         {:actor actor :loudness x :zcr x :loudness-std x :zcr-std x :peak x
                          :mfcc-mean [x] :mfcc-std [x]
                          :pitch-mean x :pitch-std x :mfcc-parts [x]})
             recordings [(recording 1 0.0) (recording 2 10.0)
                         (recording 1 2.0) (recording 2 12.0)]
             firsts (fn [] (map (comp first :vector) (with-vectors recordings)))]
         (with-redefs [speaker-normalization true] (firsts))  => [-1.0 -1.0 1.0 1.0]
         (with-redefs [speaker-normalization false] (firsts)) => [0.0 10.0 2.0 12.0]))

(facts "about prepare"
       (let [groups (prepare {:train [{:emotion :sad :vector [0.0]} {:emotion :angry :vector [2.0]}]
                              :test  [{:emotion :calm :vector [5.0]}]})]
         (.item_float (.sum (:x (:train groups)))) => 0.0
         (.item_float (.sum (:x (:test groups))))  => 4.0
         (network/tensor->vec (:y (:train groups)))        => [3 4]
         (:recordings (:test groups))              => [{:emotion :calm :vector [5.0]}]))

(facts "about network-results"
       (let [train [{:emotion :sad :vector [0.0 0.0]}
                    {:emotion :angry :vector [1.0 1.0]}]
             results (network-results 42 (prepare {:train train :validation train :test train}))]
         (:seed results)                        => 42
         (pos? (:best-epoch results))           => true
         (map :predicted (:validation results)) => [:sad :angry]
         (map :predicted (:test results))       => [:sad :angry]))

(facts "about network-results retraining"
       (let [calls (atom [])
             rows [{:emotion :sad :vector [0.0]} {:emotion :angry :vector [1.0]}]]
         (with-redefs [network/set-seed! (fn [seed] (swap! calls conj seed))
                       network/train! (fn [& args] (swap! calls conj (nth args 3)) [3.0 1.0 2.0])]
           (:best-epoch (network-results 42 (prepare {:train rows :validation rows :test rows}))) => 2
           @calls => [42 max-epochs 42 2])))

(facts "about folds"
       (count folds)  => 11
       (first folds)  => [1 2]
       (last folds)   => [21 22])

(facts "about cross-validate"
       (let [recordings (mapcat #(vector {:actor % :emotion :sad :vector [0.0]}
                                         {:actor % :emotion :angry :vector [1.0]})
                                [1 2 3])
             results (cross-validate [[1] [2] [3]] :actor recordings)]
         (map accuracy results) => (repeat 9 1.0)
         (map #(set (map :actor %)) results) => [#{1} #{1} #{1} #{2} #{2} #{2} #{3} #{3} #{3}]))

(facts "about mixed-folds"
       (let [mixed (mixed-folds 3 (map #(hash-map :actor %) (range 9)))]
         (sort (map :actor mixed))      => (range 9)
         (= (range 9) (map :actor mixed)) => false
         (frequencies (map :fold mixed)) => {0 3 1 3 2 3}))

(facts "about report"
       (let [runs [{:best-epoch 3
                    :validation [{:actual :sad :predicted :sad}]
                    :test [{:actual :sad :predicted :sad}
                           {:actual :angry :predicted :sad}]}]
             result (with-redefs [seeds [42]]
                      (report [{:actual :sad :predicted :angry}] runs
                              [[{:actual :sad :predicted :sad :actor 1}]
                               [{:actual :angry :predicted :sad :actor 2}]]))]
         (:centroid-accuracy result)   => 0.0
         (:best-epochs result)         => [3]
         (:validation-accuracy result) => [1.0]
         (:test-accuracy result)       => [0.5]
         (:cv-accuracy result)         => 0.5
         (:cv-std result)              => 0.5
         (:cv-folds result)            => [1.0 0.0]
         (:cv-per-actor result)        => {1 1.0 2 0.0}
         (:cv-per-emotion result)      => {:sad 1.0 :angry 0.0}
         (:confusion-matrix result)    => {[:sad :sad] 1 [:angry :sad] 1}))

(facts "about run"
       (str/includes? (with-out-str (run "no-such-folder")) "No recordings found")
       => true
       (with-redefs [load-dataset (constantly [{:speech? false}])]
         (str/includes? (with-out-str (run "only-songs")) "No recordings found")) => true)

(facts "about timed"
       (let [[result ms] (timed (fn [] (Thread/sleep 20) :done))]
         result    => :done
         (>= ms 20) => true))

(facts "about save-results!"
       (let [file (java.io.File/createTempFile "results" ".edn")]
         (save-results! (.getPath file) {:run 1})
         (save-results! (.getPath file) {:run 2})
         (map read-string (str/split-lines (slurp file)))
         => [{:run 1} {:run 2}]))