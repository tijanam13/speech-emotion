(ns speech-emotion.whisper-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.whisper :refer :all]))

(def tokenizer
  "Tiny vocabulary, times from token 10."
  (read-tokenizer
    (str "{\"model\": {\"vocab\": {\"Hi\": 0, \"\u0120there\": 1, \"\u00c4\u012f\": 2}},"
         " \"added_tokens\": [{\"id\": 4, \"content\": \"<|endoftext|>\"},"
         " {\"id\": 5, \"content\": \"<|startoftranscript|>\"},"
         " {\"id\": 6, \"content\": \"<|en|>\"},"
         " {\"id\": 7, \"content\": \"<|transcribe|>\"},"
         " {\"id\": 9, \"content\": \"<|notimestamps|>\"}]}")))

(facts "about read-tokenizer"
       (dissoc tokenizer :texts) => {:end 4 :first-timestamp 10 :prompt [5 6 7 10]})

(facts "about words"
       (words tokenizer [0 1]) => "Hi there"
       (words tokenizer [2])   => "\u010d")

(facts "about sentences"
       (sentences tokenizer [5 6 7 10 0 1 60 60 0 110 4] 3)
       => [{:start 0.0 :end 1.0 :words "Hi there"} {:start 1.0 :end 2.0 :words "Hi"}]
       (sentences tokenizer [5 6 7 10 0 4] 3) => [{:start 0.0 :end 3.0 :words "Hi"}]
       (sentences tokenizer [5 6 7 10 4] 3)   => []
       (sentences tokenizer [5 6 7 10 0 170 170 1 180 4] 3) => [{:start 0.0 :end 3 :words "Hi"}])

(facts "about best-index"
       (best-index (float-array [9 1 3 2]) 1 4) => 2)

(facts "about time-wins?"
       (time-wins? (float-array [1 0.5 0.5]) 0 1) => true
       (time-wins? (float-array [1 0.5 -1]) 0 1)  => false)

(facts "about next-token"
       (let [scores (float-array [1 2 0 0 0 9 9 9 9 9 3 0 4 3])]
         (next-token tokenizer [5 6 7 10] scores)         => 1
         (next-token tokenizer [5 6 7 10 1] scores)       => 12
         (next-token tokenizer [5 6 7 10 1 13] scores)    => 13
         (next-token tokenizer [5 6 7 10 1 13 13] scores) => 1
         (next-token tokenizer [5 6 7 10 1] (float-array [1 2 0 0 0 9 9 9 9 9 9 0 0 0])) => 1
         (next-token tokenizer [5 6 7 10 1 12] (float-array [9 9 9 9 5 9 9 9 9 9 9 9 0 0])) => 4))

(facts "about listen"
       (let [given (atom [])]
         (with-redefs [next-token (fn [_ _ scores] scores)]
           (listen {:prompt [5 6] :end 4} (fn [i token]
                                            (swap! given conj [i token])
                                            ([9 1 2 4] i))) => [5 6 1 2 4]
           @given => [[0 5] [1 6] [2 1] [3 2]])))

(facts "about renamed and starting-with"
       (renamed {"present_k.0" 1} "present" "self")          => {"self_k.0" 1}
       (starting-with {"self_k.0" 1 "cross_k.0" 2} "self") => {"self_k.0" 1})

(facts "about part"
       (let [sound (part (double-array 32000 (range)) 1)]
         (count sound)                             => 480000
         (map #(nth sound %) [0 15999 16000])      => [16000.0 31999.0 0.0]))

(facts "about all-sentences"
       (let [hear (fn [offset length]
                    (if (zero? offset)
                      [{:start 0.0 :end 20.0 :words "a"} {:start 25.0 :end length :words "cut"}]
                      [{:start 0.0 :end length :words "b"}]))]
         (all-sentences hear 10.0) => [{:start 0.0 :end 20.0 :words "a"}
                                       {:start 25.0 :end 10.0 :words "cut"}]
         (all-sentences hear 40.0) => [{:start 0.0 :end 20.0 :words "a"}
                                       {:start 25.0 :end 40.0 :words "b"}]
         (all-sentences (constantly []) 70.0) => []))