workspace "Fizik Tedavi Takip Sistemi" "Bilgisayarlı Görü Destekli Evde Egzersiz Takip ve Karar Destek Sistemi" {

    model {
        patient = person "Hasta" "Ev ortamında fizik tedavi egzersizlerini gerçekleştiren birey."
        therapist = person "Fizyoterapist" "Egzersiz programını reçete eden ve hasta gelişimini takip eden sağlık uzmanı."
        datasets = softwareSystem "UI-PRMD / KIMORE / IRDS" "Altın standart klinik referans hareket veri setleri." "External"

        ptSystem = softwareSystem "Fizik Tedavi Takip Sistemi" "Kamera tabanlı gerçek zamanlı iskelet ve açı analizi yapan karar destek platformu." {
            clientApp = container "Hasta Web/Mobil Uygulaması" "Kullanıcı arayüzünü sunar, kamerayı yönetir ve sesli/görsel geri bildirim verir." "React.js / WebGL"
            edgeEngine = container "Uçta Yapay Zeka Motoru (Edge AI)" "İstemci RAM'inde video karesinden eklem koordinatlarını ve açı skorunu hesaplar." "MediaPipe & OpenCV (WASM/JS)" {
                claheComp = component "CLAHE Preprocessor" "Loş ışıkta LAB uzayının L kanalına adaptif kontrast iyileştirme uygular." "OpenCV"
                mpComp = component "MediaPipe Landmark Extractor" "33 anatomik eklem noktasını (X, Y, Z, Visibility) gerçek zamanlı çıkarır." "MediaPipe BlazePose"
                angleComp = component "Angle Calculator & Filter" "3B vektörel skaler çarpım ile eklem açılarını hesaplar ve gürültüyü filtreler." "NumPy / 1-Euro Filter"
                dtwRuleComp = component "DTW Scorer & Rule Engine" "Dinamik Zaman Bükülmesi ile hızdan bağımsız skor üretir, tekrar sayar ve PO/CF kompansasyonlarını denetler." "DTW & FSM"
            }
            backendApi = container "Merkezi API Sunucusu" "Oturum yönetimi, hekim yetkilendirmesi ve metrik kaydını yönetir." "FastAPI / Python"
            database = container "İlişkisel Veritabanı" "Anonim/takma adlı hasta skorları, reçeteler ve tekrar kayıtlarını tutar." "PostgreSQL"
            doctorPanel = container "Hekim Yönetim Portalı" "Fizyoterapistin hasta gelişim grafiklerini incelediği web ekranı." "React Dashboard"
        }

        patient -> clientApp "Egzersiz yapar ve anlık geri bildirim alır"
        clientApp -> claheComp "Ham RGB kamera karelerini yerel RAM üzerinden iletir"
        claheComp -> mpComp "Kontrastı iyileştirilmiş kareyi aktarır"
        mpComp -> angleComp "33 eklem koordinatını iletir"
        angleComp -> dtwRuleComp "Filtrelenmiş eklem açı zaman serisini gönderir"
        dtwRuleComp -> clientApp "Anlık skor, tekrar sayısı ve form uyarısını döner"
        dtwRuleComp -> datasets "Referans hareket şablonlarını kullanır"
        clientApp -> backendApi "Yalnızca sayısal skor ve tekrar verisi gönderir" "JSON/HTTPS"
        backendApi -> database "Metrikleri kaydeder ve okur" "SQL/TCP"
        therapist -> doctorPanel "Egzersiz reçete eder ve gelişim raporlarını inceler"
        doctorPanel -> backendApi "Hasta raporlarını sorgular" "HTTPS"
    }

    views {
        systemContext ptSystem "SystemContext" {
            include *
            autoLayout lr
        }
        container ptSystem "Containers" {
            include *
            autoLayout lr
        }
        component edgeEngine "Components" {
            include *
            autoLayout lr
        }
        theme default
    }
}
