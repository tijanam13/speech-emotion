(ns speech-emotion.subtitles-test
       (:require [midje.sweet :refer :all]
                 [speech-emotion.subtitles :refer :all]))

(facts "about windows"
       (map vec (windows 2 (double-array (range 10)))) => [[0.0 1.0 2.0 3.0 4.0 5.0]
                                                           [2.0 3.0 4.0 5.0 6.0 7.0]
                                                           [4.0 5.0 6.0 7.0 8.0 9.0]]
       (map count (windows 2 (double-array 7)))        => [6]
       (map count (windows 2 (double-array 3)))        => [3])

(facts "about guess"
       (guess [0.1 0.2 0.05 0.05 0.6 0.0 0.0 0.0]) => {:emotion :angry :confidence 0.6})

(facts "about cues"
       (map (juxt :start :end) (cues 5.5 [{} {} {}])) => [[0 2] [2 3] [3 5.5]]
       (map (juxt :start :end) (cues 3.2 [{}]))       => [[0 3.2]]
       (cues 3.2 [])                                  => [])

(facts "about merge-cues"
       (merge-cues [{:emotion :sad :confidence 0.4 :start 0 :end 2}
                    {:emotion :sad :confidence 0.6 :start 2 :end 3}
                    {:emotion :calm :confidence 0.9 :start 3 :end 5}])
       => [{:emotion :sad :confidence 0.5 :start 0 :end 3}
           {:emotion :calm :confidence 0.9 :start 3 :end 5}])

(facts "about label"
       (label {:emotion :angry :confidence 0.784}) => "angry 78%"
       (label {:emotion :angry :confidence 0.4})   => "angry 40%"
       (label {:emotion :angry :confidence 0.39})  => "angry? 39%"
       (label {:emotion :sad :confidence 0.5 :words "Hi there."}) => "[sad 50%] Hi there.")

(facts "about wrap"
       (wrap 10 "one two three four") => ["one two" "three four"]
       (wrap 3 "longer")              => ["longer"])

(facts "about timestamp"
       (timestamp 0)       => "00:00:00,000"
       (timestamp 62.5)    => "00:01:02,500"
       (timestamp 3723.04) => "01:02:03,040")

(facts "about srt"
       (srt [{:emotion :angry :confidence 0.78 :start 0 :end 2}
             {:emotion :sad :confidence 0.2 :start 2 :end 3.5}])
       => "1\n00:00:00,000 --> 00:00:02,000\nangry 78%\n\n2\n00:00:02,000 --> 00:00:03,500\nsad? 20%\n"
       (srt []) => "")

(facts "about spoken?"
       (spoken? [0.5 0.01 0.06]) => [true false true])

(facts "about emotion-cues"
       (let [sad [0.0 0.0 0.0 0.9 0.1]
             angry [0.0 0.0 0.0 0.2 0.8]]
              (map (juxt :emotion :start :end)
                   (emotion-cues 6.5 [true true false true] [sad sad angry]))
              => [[:sad 0 3] [:angry 4 6.5]]))

(facts "about ranges"
       (ranges 10.0 [{:start 0.5 :end 2.0} {:start 3.0 :end 4.0} {:start 8.0 :end 9.5}])
       => [[0 2.5] [2.5 5.0] [7.0 10.0]])

(facts "about text-at"
       (let [cues [{:emotion :sad :confidence 0.9 :start 1 :end 2}]]
              (map #(text-at cues %) [0.5 1 1.9 2]) => [nil "sad 90%" "sad 90%" nil]))