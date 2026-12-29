(ns speech-emotion.few-sentences-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.core :as core]
            [speech-emotion.crema-d :as crema-d]
            [speech-emotion.few-sentences :refer :all]))

(facts "about models"
       (map #(% #'core/seeds) models) => [[42 7 2026] [42]])

(facts "about grouped"
       (let [groups (grouped 2 :actor [{:actor 1 :x 1} {:actor 1 :x 2}
                                       {:actor 1 :x 3} {:actor 2 :x 4}])]
         (map count groups)                    => [2 1 1]
         (map #(count (set (map :actor %))) groups) => [1 1 1]
         (sort (map :x (apply concat groups))) => [1 2 3 4])
       (let [clips [{:actor 1 :emotion :sad} {:actor 1 :emotion :angry} {:actor 1 :emotion :sad}]]
         (sort (map count (grouped 8 (shared "same") clips))) => [1 2]))

(facts "about variants"
       (with-redefs [core/model :mlp
                     core/input-rows (comp vector vector :x)
                     sentence-counts [2]
                     weights [0 2]]
         (let [clips (variants [{:actor 1 :x 0.0 :path "a"} {:actor 1 :x 2.0 :path "b"}
                                {:actor 2 :x 4.0 :path "c"} {:actor 2 :x 8.0 :path "d"}] :actor)]
           (into {} (map (juxt :path (comp vec :vector)) (filter #(= 1 (:actor %)) clips)))
           => {[2 0 "a"] [-1.0] [2 0 "b"] [1.0]
               [2 2 "a"] [(/ -3.5 1.5)] [2 2 "b"] [-1.0]})))

(facts "about setting and table"
       (setting {:path "a"})       => :all
       (setting {:path [8 0 "a"]}) => [8 0]
       (let [result (fn [path p] {:path path :actual :neutral
                                  :predicted (if (> p 0.5) :neutral :calm)
                                  :probabilities [p (- 1.0 p)]})]
         (table [[(result "a" 0.9) (result [8 0 "a"] 0.1)]
                 [(result "a" 0.8) (result [8 0 "a"] 0.2)]])
         => {:all  {:one-network [1.0 1.0] :averaged-seeds [1.0 1.0] :both-models 1.0}
             [8 0] {:one-network [0.0 0.0] :averaged-seeds [0.0 0.0] :both-models 0.0}}))

(facts "about joint-results"
       (let [clip (fn [actor emotion path] {:actor actor :emotion emotion :path path :x 1.0})
             tested (atom nil)]
         (with-redefs [crema-d/extract (fn [rs scale] (scale rs))
                       core/input-rows (comp vector vector :x)
                       core/cross-validate (fn [_ _ train only-tested]
                                             (reset! tested (map :path only-tested))
                                             [(map :path train)])
                       sentence-counts [8]
                       weights [2]]
           (joint-results [(clip 1 :sad "a") (clip 1001 :sad "b")] :actor) => ["a" "b"]
           @tested => [[8 2 "a"] [8 2 "b"]])))