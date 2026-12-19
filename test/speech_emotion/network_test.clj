(ns speech-emotion.network-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.network :refer :all]))

(facts "about float-pointer"
       (with-open [data (float-pointer [[1 2 3] [4 5 6]])]
         (.capacity data) => 6
         (.get data 0) => 1.0
         (.get data 5) => 6.0))

(facts "about float-tensor"
       (with-open [data (float-pointer [[1 2 3] [4 5 6]])]
         (let [x (float-tensor data 2 3)]
           (.numel x) => 6
           (.dim x) => 2
           (.item_float (.sum x)) => 21.0)))

(facts "about long-tensor and tensor->vec"
       (tensor->vec (long-tensor [3 1 2])) => [3 1 2])

(facts "about train! and predict"
       (let [network (make-network 2 8 2)
             rows [[-1.0 -1.0] [1.0 1.0]]
             losses (train! network rows [0 1] 200 0.05)]
         (count losses) => 200
         (< (last losses) (first losses)) => true
         (predict network rows) => [0 1]))

(facts "about set-seed!"
       (let [losses (fn []
                      (set-seed! 7)
                      (train! (make-network 2 4 2)
                              [[-1.0 -1.0] [1.0 1.0]] [0 1] 5 0.05))]
         (losses) => (losses)))