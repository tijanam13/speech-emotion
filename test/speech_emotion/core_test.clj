(ns speech-emotion.core-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.core :refer :all]))

;; one RAVDESS recording
(def wav-path "test-data/03-01-05-01-01-01-01.wav")

;; pure functions

(facts "about file-name-parts"
       (file-name-parts "03-01-05-02-01-02-12.wav")
       => ["03" "01" "05" "02" "01" "02" "12"])

(facts "about gender"
       (gender 1)  => :male
       (gender 12) => :female)

(facts "about parse-file-name"
       (let [recording (parse-file-name "03-01-05-02-01-02-12.wav")]
         (:emotion recording)    => :angry
         (:intensity recording)  => :strong
         (:statement recording)  => "Kids are talking by the door"
         (:repetition recording) => 2
         (:actor recording)      => 12
         (:gender recording)     => :female
         (:speech? recording)    => true)
       (:gender (parse-file-name "03-01-01-01-01-01-01.wav")) => :male)

(facts "about samples-from-bytes"
       (vec (samples-from-bytes (byte-array [0 64 0 -64]) 1 false)) => [0.5 -0.5]
       (vec (samples-from-bytes (byte-array [64 0]) 1 true))        => [0.5]
       (vec (samples-from-bytes (byte-array []) 1 false))           => [])

(facts "about loudness"
       (loudness [])                  => 0.0
       (loudness [0.0 0.0 0.0])       => 0.0
       (loudness [0.5 -0.5 0.5 -0.5]) => 0.5)

(facts "about zero-crossing-rate"
       (zero-crossing-rate [])                  => 0.0
       (zero-crossing-rate [1.0])               => 0.0
       (zero-crossing-rate [1.0 2.0 3.0])       => 0.0
       (zero-crossing-rate [1.0 -1.0 1.0 -1.0]) => 1.0)

(facts "about features"
       (features [0.5 -0.5 0.5 -0.5]) => {:loudness 0.5 :zcr 1.0})

(facts "about test-actor?"
       (test-actor? {:actor 23}) => true
       (test-actor? {:actor 1})  => false)

(facts "about split-by-actor"
       (let [split (split-by-actor [{:actor 1} {:actor 23} {:actor 5} {:actor 24}])]
         (map :actor (:train split)) => [1 5]
         (map :actor (:test split))  => [23 24]))

;; classification

(def train-data
  [{:emotion :angry :loudness 0.5 :zcr 0.5}
   {:emotion :angry :loudness 1.0 :zcr 1.0}
   {:emotion :sad   :loudness 0.0 :zcr 0.0}])

(facts "about average"
       (average [1 2 3])     => 2
       (average [0.25 0.75]) => 0.5)

(facts "about centroid"
       (centroid [{:loudness 0.25 :zcr 0.5} {:loudness 0.75 :zcr 1.0}])
       => {:loudness 0.5 :zcr 0.75})

(facts "about centroids"
       (centroids train-data) => {:angry {:loudness 0.75 :zcr 0.75}
                                  :sad   {:loudness 0.0 :zcr 0.0}})

(facts "about distance"
       (distance {:loudness 0.0 :zcr 0.0} {:loudness 3.0 :zcr 4.0}) => 5.0
       (distance {:loudness 0.5 :zcr 0.5} {:loudness 0.5 :zcr 0.5}) => 0.0)

(facts "about predict"
       (let [cs {:angry {:loudness 0.5 :zcr 0.5}
                 :sad   {:loudness 0.1 :zcr 0.1}}]
         (predict cs {:loudness 0.4 :zcr 0.4})   => :angry
         (predict cs {:loudness 0.05 :zcr 0.05}) => :sad))

(facts "about evaluate"
       (evaluate train-data [{:emotion :sad :loudness 0.1 :zcr 0.1}])
       => [{:actual :sad :predicted :sad}])

;; results

(def results
  [{:actual :angry :predicted :angry}
   {:actual :sad   :predicted :angry}])

(facts "about accuracy"
       (accuracy results) => 0.5)

(facts "about confusion-matrix"
       (confusion-matrix results) => {[:angry :angry] 1
                                      [:sad :angry]   1})

;; functions that read files

(facts "about wav-files"
       (count (wav-files "test-data")) => 1)

(facts "about load-dataset"
       (let [recording (first (load-dataset "test-data"))]
         (:emotion recording) => :angry
         (:actor recording)   => 1))

(facts "about audio-info"
       (let [info (audio-info wav-path)]
         (:sample-rate info)     => 48000.0
         (:bits-per-sample info) => 16))

(facts "about load-samples"
       (pos? (count (load-samples wav-path))) => true)

(facts "about extract-features"
       (:emotion (extract-features {:emotion :angry :path wav-path})) => :angry)
