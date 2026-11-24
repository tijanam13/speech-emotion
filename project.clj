(defproject speech-emotion "0.1.0-SNAPSHOT"
  :description "Speech emotion recognition with neural networks"
  :url "https://github.com/tijanam13/speech-emotion"
  :license {:name "EPL-2.0" :url "https://www.eclipse.org/legal/epl-2.0/"}
  :dependencies [[org.clojure/clojure "1.12.2"]
                 [org.uncomplicate/clojure-sound "0.3.0"]
                 [org.bytedeco/pytorch-platform "2.5.1-1.5.11"]]
  :main ^:skip-aot speech-emotion.core
  :target-path "target/%s"
  :jvm-opts ["--enable-native-access=ALL-UNNAMED"]
  :profiles {:dev     {:dependencies [[midje "1.10.10"]]
                       :plugins      [[lein-midje "3.2.2"]]}
             :uberjar {:aot :all
                       :jvm-opts ["-Dclojure.compiler.direct-linking=true"]}})
