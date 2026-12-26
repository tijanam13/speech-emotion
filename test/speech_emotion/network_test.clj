(ns speech-emotion.network-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.network :refer :all]))

(def x [[-1.0 -1.0] [1.0 1.0]])

(facts "about float-tensor"
       (let [t (float-tensor [[1 2 3] [4 5 6]])]
         [(.size t 0) (.size t 1)] => [2 3]
         (.item_float (.sum t))    => 21.0))

(facts "about long-tensor and tensor->vec"
       (tensor->vec (long-tensor [3 1 2])) => [3 1 2])

(facts "about forward"
       (let [p (.exp (forward (make-network 2 4 3) (float-tensor [[1.0 2.0] [3.0 4.0]])))]
         [(.size p 0) (.size p 1)] => [2 3]
         (.item_float (.sum p))    => (roughly 2.0 1e-5)))

(facts "about train! and predict"
       (let [network (make-network 2 8 2)
             losses (train! network (float-tensor x) (long-tensor [0 1]) 200 0.05)]
         (count losses)                    => 200
         (< (last losses) (first losses))  => true
         (predict network (float-tensor x)) => [0 1]))

(facts "about train! with report"
       (train! (make-network 2 4 2) (float-tensor x) (long-tensor [0 1]) 3 0.05 (constantly :x))
       => [:x :x :x])

(facts "about loss"
       (let [network (make-network 2 8 2)
             before (loss network (float-tensor x) (long-tensor [0 1]))]
         (train! network (float-tensor x) (long-tensor [0 1]) 200 0.05)
         (< (loss network (float-tensor x) (long-tensor [0 1])) before) => true))

(facts "about set-seed!"
       (let [losses (fn []
                      (set-seed! 7)
                      (train! (make-network 2 4 2) (float-tensor x) (long-tensor [0 1]) 5 0.05))]
         (losses) => (losses)))