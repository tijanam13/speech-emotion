(ns speech-emotion.analysis-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.analysis :refer :all]))

;; labels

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

(facts "about test-actor?"
       (test-actor? {:actor 23}) => true
       (test-actor? {:actor 1})  => false)

(facts "about split-by-actor"
       (let [split (split-by-actor [{:actor 1} {:actor 23} {:actor 5} {:actor 24}])]
         (map :actor (:train split)) => [1 5]
         (map :actor (:test split))  => [23 24]))

;; features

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

(facts "about frames"
       (frames 2 2 [1 2 3 4 5]) => [[1 2] [3 4]]
       (frames 2 1 [1 2 3])     => [[1 2] [2 3]]
       (frames 4 2 [1 2])       => [[1 2]])

(facts "about peak"
       (peak [0.1 0.7 0.3]) => 0.7
       (peak [])            => 0.0)

(facts "about features"
       (features [0.5 -0.5 0.5 -0.5])
       => {:loudness 0.5 :zcr 1.0 :loudness-std 0.0 :zcr-std 0.0 :peak 0.5})

;; classifier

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

(facts "about emotion-accuracy"
       (emotion-accuracy results) => {:angry 1.0 :sad 0.0})

(facts "about summary"
       (summary results results)
       => {:centroid-accuracy   0.5
           :network-accuracy    0.5
           :network-per-emotion {:angry 1.0 :sad 0.0}})

;; network data

(facts "about emotion-index and index->emotion"
       (emotion-index :neutral)    => 0
       (emotion-index :surprised)  => 7
       (index->emotion 4)          => :angry
       (index->emotion (emotion-index :sad)) => :sad)

(facts "about feature-vector"
       (feature-vector {:emotion :sad :loudness 0.1 :zcr 0.2
                        :loudness-std 0.3 :zcr-std 0.4 :peak 0.5})
       => [0.1 0.2 0.3 0.4 0.5])

(facts "about std-dev"
       (std-dev [1.0 1.0 1.0]) => 0.0
       (std-dev [0.0 2.0])     => 1.0)

(facts "about feature-stats"
       (feature-stats [[0.0 1.0] [2.0 1.0]]) => {:means [1.0 1.0] :stds [1.0 0.0]})

(facts "about normalize"
       (normalize {:means [1.0 1.0] :stds [1.0 0.0]} [2.0 5.0]) => [1.0 0.0])

(facts "about label-results"
       (label-results [:sad :angry] [:sad :calm])
       => [{:actual :sad :predicted :sad} {:actual :angry :predicted :calm}])