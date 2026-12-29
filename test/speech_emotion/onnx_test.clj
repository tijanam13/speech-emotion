(ns speech-emotion.onnx-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.onnx :refer :all]))

(facts "about varint"
       (varint 5)   => [5]
       (varint 300) => [172 2])

(facts "about message"
       (vec (message [1 5]))               => [8 5]
       (vec (message [2 "ab"]))            => [18 2 97 98]
       (vec (message [3 (message [1 5])])) => [26 2 8 5]
       (vec (message))                     => [])

(facts "about float-bytes"
       (vec (float-bytes (float-array [1.0 -2.0]))) => [0 0 -128 63 0 0 0 -64])

(facts "about attribute"
       (vec (attribute ["axis" 1]))  => [10 4 97 120 105 115 -96 1 2 24 1]
       (vec (attribute ["k" [3 4]])) => [10 1 107 -96 1 7 64 3 64 4])

(facts "about nodes"
       (with-redefs [node vector]
         (nodes [["Gemm" ["w"] {"transB" 1}] ["Relu"] ["Softmax"]])
         => [["Gemm" ["sound" "w"] "step1" {"transB" 1}]
             ["Relu" ["step1"] "step2" nil]
             ["Softmax" ["step2"] "probabilities" nil]]))

(facts "about cnn-steps"
       (map first (cnn-steps [16])) => ["Conv" "BatchNormalization" "Relu" "MaxPool"
                                        "AveragePool" "Flatten" "Gemm" "Softmax"]
       (second (first (cnn-steps [16]))) => ["conv16.weight" "conv16.bias"])