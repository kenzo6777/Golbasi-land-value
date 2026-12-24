"""Turkish texts of the web app: English text in app.py -> Turkish text.

To correct a translation, change only the right-hand side. Words in {curly brackets} are filled in by the app and
must stay as they are. A text that is missing here is shown in English.
"""

ABOUT = """
- **Study area:** Gölbaşı district, Ankara (FAO GAUL boundary), UTM 36N (EPSG:32636).
- **Data:** {n} land listings (asking prices) collected manually from public online ads, Nov–Dec 2026.
- **Features ({k}):** parcel attributes from the ads (area, zoning, KAKS, gabari, title type, seller type);
  distances from OpenStreetMap (motorway, main road, lakes, schools, hospitals, shops, industry, Gölbaşı and Ankara
  centres, services within 2 km); satellite values from Google Earth Engine (SRTM elevation and slope, Sentinel-2 NDVI
  and NDBI Jun–Nov 2026, ESA WorldCover built-up and cropland share within 500 m, VIIRS night lights).
- **Models:** Random Forest, XGBoost and LightGBM, tuned with random search and evaluated with **spatial block
  cross-validation** ({cv}). Best model: **{best}**.
- **Map:** values predicted on a 30 m grid (the app uses a 90 m version) for a typical parcel. The parcel choices at the
  top of each page change it.
- **Why this price?** The reasons under each estimate are SHAP values, calculated exactly for that parcel. The model
  predicts the logarithm of the price, so each reason multiplies the price. To show TL per m², the difference between the
  average listing (the model's mean prediction, a geometric mean) and the estimate is shared out in proportion to the
  SHAP values.
- **Decision support:** value-class filter, budget and best-value search, and "what if" scenarios (hospital, school,
  shop, road, metro proxy).
"""

TR = {
    # ---- project
    ABOUT: """
- **Çalışma alanı:** Ankara'nın Gölbaşı ilçesi (FAO GAUL sınırı), UTM 36N (EPSG:32636).
- **Veri:** Kasım–Aralık 2026'da herkese açık internet ilanlarından elle toplanan {n} arsa ve arazi ilanı (istenen fiyatlar).
- **Değişkenler ({k}):** ilanlardaki parsel özellikleri (alan, imar durumu, KAKS, gabari, tapu türü, satıcı türü);
  OpenStreetMap mesafeleri (otoyol, ana yol, göller, okullar, hastaneler, mağazalar, sanayi, Gölbaşı ve Ankara
  merkezleri, 2 km içindeki hizmetler); Google Earth Engine uydu değerleri (SRTM yükseklik ve eğim, Haziran–Kasım 2026
  Sentinel-2 NDVI ve NDBI, 500 m içindeki ESA WorldCover yapılaşma ve tarım alanı oranı, VIIRS gece ışıkları).
- **Modeller:** Rastgele arama ile ayarlanan ve **mekânsal blok çapraz doğrulama** ({cv}) ile değerlendirilen
  Random Forest, XGBoost ve LightGBM. En iyi model: **{best}**.
- **Harita:** tipik bir parsel için 30 m'lik ızgarada tahmin edilen değerler (uygulama 90 m'lik sürümü kullanır).
  Sayfaların üstündeki parsel seçimleri haritayı değiştirir.
- **Neden bu fiyat?** Her tahminin altındaki nedenler, o parsel için tam olarak hesaplanan SHAP değerleridir. Model
  fiyatın logaritmasını tahmin eder; bu nedenle her neden fiyatı bir katsayıyla çarpar. m² başına TL göstermek için
  ortalama ilan (modelin ortalama tahmini, geometrik ortalama) ile tahmin arasındaki fark, SHAP değerleriyle orantılı
  olarak paylaştırılır.
- **Karar desteği:** değer sınıfı filtresi, bütçeye göre ve en uygun yer araması, yeni tesis senaryoları (hastane, okul,
  mağaza, yol, yaklaşık metro).
""",
    "A GIS and ML-Based Land Parcel Valuation System for Decision Support – Gölbaşı (Ankara)":
        "Karar Destek Amaçlı CBS ve Makine Öğrenmesi Tabanlı Arazi Parseli Değerleme Sistemi – Gölbaşı (Ankara)",
    "CME434 Geographic Information Systems · Karabük University · Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab":
        "CME434 Coğrafi Bilgi Sistemleri · Karabük Üniversitesi · Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab",
    " and ": " ve ",
    "Disclaimer": "Yasal uyarı",
    "This is a student project for education only. The values are estimates of a machine-learning model trained on a "
    "small number of asking prices from publicly visible online listings (Gölbaşı, Nov–Dec 2026). Asking prices are not "
    "sale prices, and the model has a typical error of tens of percent. The results are <b>not an official or licensed "
    "valuation</b> and must not be the only basis for buying, selling, lending or tax decisions. No personal data "
    "(seller names, phone numbers, ad URLs) is stored or shown.":
        "Bu, yalnızca eğitim amaçlı bir öğrenci projesidir. Değerler, herkese açık internet ilanlarındaki az sayıda "
        "istenen fiyatla (Gölbaşı, Kasım–Aralık 2026) eğitilmiş bir makine öğrenmesi modelinin tahminleridir. İstenen "
        "fiyat satış fiyatı değildir ve modelin tipik hatası yüzde onlarca düzeyindedir. Sonuçlar <b>resmî veya lisanslı "
        "bir değerleme değildir</b>; alım, satım, kredi veya vergi kararlarının tek dayanağı olmamalıdır. Kişisel veri "
        "(satıcı adı, telefon numarası, ilan bağlantısı) saklanmaz ve gösterilmez.",

    # ---- menu
    "Gölbaşı Land Value": "Gölbaşı Arazi Değeri",
    "Land Value": "Arazi Değeri",
    "Language": "Dil",
    "Value map": "Değer haritası",
    "Price check": "Fiyat kontrolü",
    "Budget search": "Bütçe araması",
    "What if": "Senaryolar",
    "Listings": "İlanlar",
    "Your data": "Kendi veriniz",
    "About": "Hakkında",

    # ---- parcel form
    "Zoning (imar)": "İmar durumu",
    "Other = Ticari, Bağ & Bahçe or not specified": "Diğer = Ticari, Bağ & Bahçe veya belirtilmemiş",
    "Tarla (field)": "Tarla",
    "Villa": "Villa",
    "Konut (housing)": "Konut",
    "Other": "Diğer",
    "Parcel area (m²)": "Parsel alanı (m²)",
    "More details": "Diğer ayrıntılar",
    "Set KAKS and gabari myself": "KAKS ve gabariyi kendim gireceğim",
    "Off: the most common values of this zoning in the listings are used":
        "Kapalıyken ilanlarda bu imar durumu için en sık görülen değerler kullanılır",
    "Gabari (m)": "Gabari (m)",
    "Shared title (hisseli tapu)": "Hisseli tapu",
    "Sold by owner (sahibinden)": "Sahibinden satılık",
    "Model in use: {model}": "Kullanılan model: {model}",
    "XGBoost": "XGBoost",
    "(original)": "(özgün)",
    "retrained": "yeniden eğitilmiş",
    "(session)": "(bu oturum)",
    "Place": "Konum",
    "Choose a mahalle or type 39.79, 32.80": "Mahalle seçin veya 39.79, 32.80 yazın",
    "That place was not found. Choose a mahalle from the list, or type latitude and longitude like this: 39.79, 32.80":
        "Bu konum bulunamadı. Listeden bir mahalle seçin veya enlem ve boylamı şöyle yazın: 39.79, 32.80",
    "Where is the parcel?": "Parsel nerede?",
    "Pick a mahalle or type coordinates in the Place box above, or start with one of these. A point you click on the "
    "value map also works here.":
        "Yukarıdaki Konum kutusundan bir mahalle seçin, koordinat yazın veya aşağıdakilerden biriyle başlayın. Değer "
        "haritasında tıkladığınız nokta burada da geçerlidir.",
    "Mahalles with the most listings": "En çok ilan bulunan mahalleler",
    "This point is outside Gölbaşı district, or on a lake. Choose a place inside the boundary.":
        "Bu nokta Gölbaşı ilçesinin dışında veya bir gölün üzerinde. Sınırın içinde bir konum seçin.",

    # ---- value map
    "What is land worth in Gölbaşı?": "Gölbaşı'nda arazi ne kadar eder?",
    "Gölbaşı land values drawn as a landscape: the north, near Ankara, is highest":
        "Gölbaşı arazi değerlerinin yeryüzü şekli olarak çizimi: Ankara'ya yakın kuzey en yüksek",
    "Click the map for an estimated price per m². The estimates come from {n} land listings, OpenStreetMap distances and "
    "satellite data.":
        "Tahminî m² fiyatını görmek için haritaya tıklayın. Tahminler {n} arazi ilanına, OpenStreetMap mesafelerine ve "
        "uydu verilerine dayanır.",
    "Computing the value map …": "Değer haritası hesaplanıyor …",
    "Show": "Göster",
    "Price per m²": "m² fiyatı",
    "Price index": "Fiyat endeksi",
    "District median: **{v} TL/m²**": "İlçe medyanı: **{v} TL/m²**",
    "District median = **100**": "İlçe medyanı = **100**",
    "Click a class to show only those areas": "Yalnızca o alanları görmek için bir sınıfa tıklayın",
    "These classes cover {p} of the district, about {km2} km².":
        "Seçilen sınıfların ilçedeki payı {p}, alanı yaklaşık {km2} km².",
    "Click the map": "Haritaya tıklayın",
    "You will see the estimated price for a {zoning} parcel of {area} m² at that point, its typical range, and the "
    "listings closest to it.":
        "O noktadaki {area} m² büyüklüğünde bir parselin (imar durumu: {zoning}) tahminî fiyatını, tipik fiyat aralığını "
        "ve en yakın ilanları görürsünüz.",
    "You can also pick a mahalle in the Place box.": "Konum kutusundan bir mahalle de seçebilirsiniz.",
    "Near {place}": "{place} yakını",
    "million TL": "milyon TL",
    "<b>{total}</b> for {area} m²": "{area} m² için <b>{total}</b>",
    "Dearer than {p} of the district.": "İlçenin {p} kadarından daha pahalı.",
    "Typical range {low} to {high} TL/m². Price index {index}, {compare}.":
        "Tipik aralık {low} – {high} TL/m². Fiyat endeksi {index}: {compare}.",
    "about the same as the district median": "ilçe medyanıyla yaklaşık aynı",
    "{x} times the district median": "ilçe medyanının {x} katı",
    "{p} above the district median": "ilçe medyanının {p} üzerinde",
    "{p} below the district median": "ilçe medyanının {p} altında",
    "Check an asking price here": "Buradaki bir fiyatı kontrol et",
    "Distances": "Mesafeler",
    "Nearest listings": "En yakın ilanlar",
    "All data": "Tüm veriler",
    "value": "değer",
    "Ankara centre": "Ankara merkezi",
    "Gölbaşı centre": "Gölbaşı merkezi",
    "Main road": "Ana yol",
    "Health facility": "Sağlık kuruluşu",
    "School": "Okul",
    "Shop": "Mağaza",
    "Lake": "Göl",
    "closer than {p} of the district": "ilçenin {p} kadarından yakın",
    "{km} km away": "{km} km uzakta",
    "Download this map": "Bu haritayı indir",
    "Grid values (CSV, 90 m)": "Izgara değerleri (CSV, 90 m)",
    "Map (GeoTIFF, 90 m, EPSG:32636)": "Harita (GeoTIFF, 90 m, EPSG:32636)",

    # ---- why this price
    "Why this price?": "Neden bu fiyat?",
    "Start from the average listing. Each reason then adds or takes away TL per m².":
        "Ortalama ilandan başlanır. Her neden m² başına TL ekler veya çıkarır.",
    "Average listing": "Ortalama ilan",
    "This estimate": "Bu tahmin",
    "{n} smaller reasons": "Daha küçük {n} neden",
    "Multiplies the price by {x}": "Fiyatı {x} ile çarpar",
    "The reasons show how the model reached its estimate (SHAP values). They are patterns in the listings, not proof that "
    "one thing causes a price.":
        "Nedenler, modelin tahmine nasıl ulaştığını gösterir (SHAP değerleri). Bunlar ilanlardaki örüntülerdir; bir "
        "etkenin fiyata yol açtığını kanıtlamaz.",
    "Zoning and building rights": "İmar durumu ve yapılaşma hakkı",
    "Parcel size": "Parsel büyüklüğü",
    "Title and seller": "Tapu ve satıcı",
    "Distance to Ankara centre": "Ankara merkezine uzaklık",
    "Distance to Gölbaşı centre": "Gölbaşı merkezine uzaklık",
    "Distance to a health facility": "Sağlık kuruluşuna uzaklık",
    "Distance to a shop": "Mağazaya uzaklık",
    "Distance to a school": "Okula uzaklık",
    "Services within 2 km": "2 km içindeki hizmetler",
    "Distance to a main road": "Ana yola uzaklık",
    "Distance to a motorway": "Otoyola uzaklık",
    "Distance to a lake": "Göle uzaklık",
    "Distance to industry": "Sanayiye uzaklık",
    "Buildings, fields and night lights": "Yapılar, tarlalar ve gece ışıkları",
    "Height and slope": "Yükseklik ve eğim",
    "KAKS not given": "KAKS belirtilmemiş",
    "Shared title": "Hisseli tapu",
    "Single title": "Müstakil tapu",
    "sold by owner": "sahibinden",
    "sold by an agency": "emlak ofisinden",
    "Within 500 m: {built} built-up, {crop} cropland": "500 m içinde: {built} yapılaşma, {crop} tarım alanı",
    "{h} m above sea level, slope {s}°": "Deniz seviyesinden {h} m yüksekte, eğim {s}°",
    "{here} (typical listing: {usual})": "{here} (tipik ilan: {usual})",

    # ---- price check
    "Is the asking price fair?": "İstenen fiyat makul mü?",
    "Enter the parcel, its place and the price in the advert. A price within ±{p} of the model estimate is called fair.":
        "Parseli, konumunu ve ilandaki fiyatı girin. Model tahmininden en fazla ±{p} farklı olan fiyat makul sayılır.",
    "Asking price (total TL)": "İstenen fiyat (toplam TL)",
    "<b>{total} TL</b> in total<br><b>{unit} TL</b> per m²": "Toplam <b>{total} TL</b><br>m² başına <b>{unit} TL</b>",
    "Fair": "Makul",
    "The asking price is within ±{p} of the estimate.": "İstenen fiyat ile tahmin arasındaki fark ±{p} sınırının içinde.",
    "Overpriced": "Fazla pahalı",
    "Unfair": "Makul değil",
    "The price is too high: {p} above the estimate.": "Fiyat çok yüksek: tahminin {p} üzerinde.",
    "The price is too low: {p} below the estimate.": "Fiyat çok düşük: tahminin {p} altında.",
    "The price is far too high: {x} times the estimate.": "Fiyat aşırı yüksek: tahminin {x} katı.",
    "The price is far too low: more than {p} below the estimate.":
        "Fiyat aşırı düşük: tahminin altında, fark {p} oranından fazla.",
    "The difference is still within the model's typical error, so the price may be fine.":
        "Fark yine de modelin tipik hatası içinde; bu nedenle fiyat uygun olabilir.",
    "Check what justifies the price: view, road frontage, permits or infrastructure.":
        "Fiyatı neyin haklı çıkardığını araştırın: manzara, yola cephe, izinler veya altyapı.",
    "Possibly a bargain, or there is a reason: a shared title, no road access or legal issues. Check carefully.":
        "Fırsat olabilir veya bir nedeni vardır: hisseli tapu, yol bağlantısının olmaması veya hukuki sorunlar. Dikkatle "
        "inceleyin.",
    "Place: near {place} ({xy}). Estimate: {est} TL/m². The model's typical error ({err}) is larger than the ±{p} band, "
    "so treat this as a first indication, not a final judgement. The curve assumes evenly spread (normal) errors on a "
    "log price scale.":
        "Konum: {place} yakını ({xy}). Tahmin: {est} TL/m². Modelin tipik hatası ({err}) ±{p} bandından büyüktür; bu "
        "nedenle sonucu kesin bir yargı değil, ilk fikir olarak değerlendirin. Eğri, hataların logaritmik fiyat ölçeğinde "
        "normal dağıldığını varsayar.",
    "Estimate": "Tahmin",
    "Asking price": "İstenen fiyat",
    "Fair, within ±{p}": "Makul, ±{p} içinde",
    "Typical model error, {a} to {b}": "Tipik model hatası, {a} – {b}",

    # ---- listings
    "Land listings": "Arazi ilanları",
    "{n} land adverts collected in December 2026. The prices are asking prices.":
        "Aralık 2026'da toplanan {n} arazi ilanı. Fiyatlar, satıcıların istediği fiyatlardır.",
    "Zoning": "İmar durumu",
    "All": "Tümü",
    "Search": "Ara",
    "Mahalle, zoning, title type": "Mahalle, imar, tapu türü",
    "Price (TL/m²)": "Fiyat (TL/m²)",
    "Area (m²)": "Alan (m²)",
    "No listings match. Remove a filter or widen the price and area ranges.":
        "Eşleşen ilan yok. Bir filtreyi kaldırın veya fiyat ve alan aralıklarını genişletin.",
    "**{n} of {total} listings**, median {v} TL/m²": "**{total} ilandan {n} tanesi**, medyan {v} TL/m²",
    "Asking price (TL/m²)": "İstenen fiyat (TL/m²)",
    "Median asking price by mahalle": "Mahallelere göre istenen medyan fiyat",
    "No mahalle has {n} or more listings with these filters.": "Bu filtrelerle en az {n} ilanı olan mahalle yok.",
    "{place}: median {v} TL/m² from {n} listings": "{place}: {n} ilanın medyanı {v} TL/m²",
    "Showing the {top} highest of {n}.": "{n} mahalleden en pahalı {top} tanesi gösteriliyor.",
    "TL/m², mahalles with at least {n} listings.{more} Zoning differs between mahalles, so filter by zoning for a fairer "
    "comparison.":
        "TL/m², en az {n} ilanı olan mahalleler.{more} İmar durumu mahalleden mahalleye değişir; daha adil bir "
        "karşılaştırma için imar durumuna göre filtreleyin.",
    "No.": "No.",
    "Price (TL)": "Fiyat (TL)",
    "Title": "Tapu",
    "Seller type": "Satıcı türü",
    "Date": "Tarih",
    "Lat": "Enlem",
    "Lon": "Boylam",
    "Download these listings (CSV)": "Bu ilanları indir (CSV)",

    # ---- budget search
    "What can your budget buy?": "Bütçeniz nereye yeter?",
    "See where your parcel fits the budget, and which affordable places have the best access to the city and services "
    "for their price.":
        "Parselinizin bütçeye nerede uyduğunu ve uygun fiyatlı yerlerden hangilerinin fiyatına göre şehre ve hizmetlere en "
        "iyi erişimi sunduğunu görün.",
    "Total budget (TL)": "Toplam bütçe (TL)",
    "Maximum price per m²": "En yüksek m² fiyatı",
    "Optional conditions (km, 0 = no limit)": "İsteğe bağlı en fazla mesafe (km, 0 = sınır yok)",
    "to Ankara centre": "Ankara merkezine",
    "to a main road": "ana yola",
    "to health facility": "sağlık kuruluşuna",
    "to a school": "okula",
    "**{n}** of {total} cells fit the budget and conditions (about {km2} km², {p} of the district).":
        "{total} hücreden **{n}** tanesi bütçeye ve koşullara uyuyor (yaklaşık {km2} km², ilçedeki payı {p}).",
    "Nothing fits. Increase the budget, reduce the parcel area or relax the conditions.":
        "Uygun yer yok. Bütçeyi artırın, parsel alanını küçültün veya koşulları gevşetin.",
    "Estimated price of the areas that fit (TL/m²)": "Uygun alanların tahminî fiyatı (TL/m²)",
    "Best-value places within the budget": "Bütçeye uygun en avantajlı yerler",
    "Best value = highest access score for the price (access score ÷ price index). The access score ranks every cell by "
    "its distance to Ankara and Gölbaşı centres, main roads, health facilities, schools and shops. The 10 places are at "
    "least 1.5 km apart.":
        "En avantajlı = fiyatına göre en yüksek erişim puanı (erişim puanı ÷ fiyat endeksi). Erişim puanı her hücreyi "
        "Ankara ve Gölbaşı merkezlerine, ana yollara, sağlık kuruluşlarına, okullara ve mağazalara uzaklığına göre "
        "sıralar. 10 yer birbirinden en az 1,5 km uzaktadır.",
    "rank": "sıra",
    "nearest mahalle": "en yakın mahalle",
    "lat": "enlem",
    "lon": "boylam",
    "TL/m²": "TL/m²",
    "total price (TL)": "toplam fiyat (TL)",
    "access score (0–100)": "erişim puanı (0–100)",
    "Ankara centre (km)": "Ankara merkezi (km)",
    "main road (km)": "ana yol (km)",
    "health (km)": "sağlık (km)",
    "Look closer at": "Yakından bak",
    "Show it on the value map": "Değer haritasında göster",
    "Affordable cells (CSV)": "Bütçeye uygun hücreler (CSV)",

    # ---- what if
    "What if something new is built?": "Yeni bir tesis yapılırsa ne olur?",
    "Choose a facility and a place. The app updates the distances of every map cell and predicts the land values again "
    "with the same model.":
        "Bir tesis ve konum seçin. Uygulama her harita hücresinin mesafelerini günceller ve arazi değerlerini aynı modelle "
        "yeniden tahmin eder.",
    "New facility": "Yeni tesis",
    "Hospital / health centre": "Hastane / sağlık merkezi",
    "Shop / market": "Mağaza / market",
    "New main-road access": "Yeni ana yol bağlantısı",
    "Metro station (proxy)": "Metro istasyonu (yaklaşık)",
    "Park": "Park",
    "Our model has no park variable (we did not use distance to parks, see the report), so a park cannot change the "
    "prediction. Choose another facility.":
        "Modelimizde park değişkeni yok (parklara uzaklığı kullanmadık, rapora bakın); bu nedenle park tahmini "
        "değiştiremez. Başka bir tesis seçin.",
    "Value at the site": "Tesis yerindeki değer",
    "Cells that change ≥ 1%": "En az %1 değişen hücreler",
    "Median change there": "Bu hücrelerde medyan değişim",
    "New district median": "Yeni ilçe medyanı",
    "Metro station (proxy): our features have no rail variable, so a station is treated as a new main-road access point "
    "plus a shopping/service hub (shops open around stations).":
        "Metro istasyonu (yaklaşık): değişkenlerimizde raylı sistem yok; bu nedenle istasyon, yeni bir ana yol bağlantısı "
        "ve alışveriş/hizmet merkezi olarak ele alınır (istasyonların çevresinde mağazalar açılır).",
    "Change in value": "Değerdeki değişim",
    "< −10%": "< −%10",
    "−10 to −2%": "−%10 ile −%2",
    "±2%": "±%2",
    "+2 to +10%": "+%2 ile +%10",
    "+10 to +25%": "+%10 ile +%25",
    "+25 to +50%": "+%25 ile +%50",
    "> +50%": "> +%50",
    "Tree models change in steps, so the effect is not perfectly smooth, and a facility far from everything can have "
    "almost no effect. These are model scenarios, not forecasts.":
        "Ağaç modelleri basamak basamak değişir; bu nedenle etki tam düzgün değildir ve her şeye uzak bir tesisin neredeyse "
        "hiç etkisi olmayabilir. Bunlar model senaryolarıdır, öngörü değildir.",
    "Scenario result (CSV)": "Senaryo sonucu (CSV)",

    # ---- your data
    "Use your own listings": "Kendi ilanlarınızı kullanın",
    "Upload a CSV or GeoJSON file to get an estimate for every row, and retrain the model with your data if you like.":
        "Her satır için tahmin almak üzere bir CSV veya GeoJSON dosyası yükleyin; isterseniz modeli verilerinizle yeniden "
        "eğitin.",
    "Required columns: {required}; optional: {optional}. Zoning values: Tarla, Villa, Konut, Ticari, Bağ & Bahçe. Do "
    "**not** include seller names or phone numbers.":
        "Zorunlu sütunlar: {required}; isteğe bağlı: {optional}. İmar değerleri: Tarla, Villa, Konut, Ticari, Bağ & Bahçe. "
        "Satıcı adı veya telefon numarası **eklemeyin**.",
    "Download a template CSV": "Örnek CSV indir",
    "Download a template GeoJSON": "Örnek GeoJSON indir",
    "GeoJSON: points or parcel polygons with the same properties. For a polygon the centroid is used as the location, "
    "and m² is calculated from the polygon if it is not given.":
        "GeoJSON: aynı özelliklere sahip noktalar veya parsel poligonları. Poligonlarda konum olarak merkez nokta "
        "kullanılır; m² verilmemişse poligondan hesaplanır.",
    "Upload CSV or GeoJSON": "CSV veya GeoJSON yükle",
    "Could not read the file: {error}": "Dosya okunamadı: {error}",
    "Missing required columns: {cols}": "Eksik zorunlu sütunlar: {cols}",
    "missing / non-numeric value": "eksik veya sayısal olmayan değer",
    "price and m² must be > 0": "fiyat ve m² 0'dan büyük olmalı",
    "price per m² outside 50–100,000 TL": "m² fiyatı 50–100.000 TL dışında",
    "location outside Gölbaşı": "konum Gölbaşı dışında",
    "duplicate row": "yinelenen satır",
    "**Validation:** {ok} valid rows, {bad} rejected.": "**Doğrulama:** {ok} geçerli satır, {bad} reddedildi.",
    "problem": "sorun",
    "valid": "geçerli",
    "Predictions for the uploaded listings": "Yüklenen ilanlar için tahminler",
    "Asked (TL/m²)": "İstenen (TL/m²)",
    "Estimate (TL/m²)": "Tahmin (TL/m²)",
    "Difference (%)": "Fark (%)",
    "Verdict": "Sonuç",
    "Download predictions (CSV)": "Tahminleri indir (CSV)",
    "Retrain the model with these listings": "Modeli bu ilanlarla yeniden eğit",
    "The {model} model is trained again on the original {old} listings + {new} new ones, with the same settings, and "
    "tested with 5 km spatial block cross-validation.":
        "{model} modeli, özgün {old} ilan ve {new} yeni ilanla aynı ayarlarla yeniden eğitilir ve 5 km'lik mekânsal blok "
        "çapraz doğrulama ile sınanır.",
    "Retrain now": "Şimdi yeniden eğit",
    "Training …": "Eğitiliyor …",
    "model": "model",
    "listings": "ilan sayısı",
    "spatial CV R²": "mekânsal ÇD R²",
    "RMSE (TL/m²)": "RMSE (TL/m²)",
    "original data": "özgün veri",
    "original + uploaded": "özgün + yüklenen",
    "Use the retrained model in this session": "Yeniden eğitilen modeli bu oturumda kullan",
    "Retrained model (.joblib)": "Yeniden eğitilen model (.joblib)",
    "Combined training data (CSV)": "Birleşik eğitim verisi (CSV)",
    "Go back to the original model": "Özgün modele dön",

    # ---- about
    "How it works": "Nasıl çalışır?",
    "The data, the models and how well they perform, with every file to download.":
        "Veriler, modeller ve başarımları; tüm dosyalar indirilebilir.",
    "GroupKFold 5 folds on 5000 m spatial blocks": "5000 m'lik mekânsal bloklarda 5 katlı GroupKFold",
    "Model performance (spatial block CV)": "Model başarımı (mekânsal blok çapraz doğrulama)",
    "spatial block": "mekânsal blok",
    "Cross-validation": "Çapraz doğrulama",
    "R² (log price)": "R² (log fiyat)",
    "RMSE (log price)": "RMSE (log fiyat)",
    "Moran's I of the best model's residuals: I = {i}, p = {p}": "En iyi modelin artıkları için Moran's I: I = {i}, p = {p}",
    "30 m value map": "30 m değer haritası",
    "Price index map": "Fiyat endeksi haritası",
    "LISA clusters": "LISA kümeleri",
    "Moran scatter plot": "Moran saçılım grafiği",
    "SHAP summary": "SHAP özeti",
    "Observed vs predicted": "Gözlenen ve tahmin edilen",
    "Spatial CV blocks": "Mekânsal çapraz doğrulama blokları",
    "Data dictionary": "Veri sözlüğü (İngilizce)",
    "Downloads": "İndirilebilir dosyalar",
    "Regression dataset (CSV)": "Regresyon veri seti (CSV)",
    "Listings (CSV)": "İlanlar (CSV)",
    "30 m value map (GeoTIFF)": "30 m değer haritası (GeoTIFF)",
    "Listings – value_points.shp (zipped shapefile)": "İlanlar – value_points.shp (sıkıştırılmış shapefile)",
    "Listings (GeoJSON)": "İlanlar (GeoJSON)",
    "District boundary (GeoJSON)": "İlçe sınırı (GeoJSON)",

    # ---- guide
    "Guide": "Rehber",
    "New here? Read the guide": "İlk kez mi buradasınız? Rehberi okuyun",
    "How to use this website": "Bu site nasıl kullanılır?",
    "A short guide for your first visit: what each page does, and what the colours on the map mean.":
        "İlk ziyaretiniz için kısa bir rehber: her sayfa ne işe yarar, haritadaki renkler ne anlama gelir?",
    "This website estimates the price of land anywhere in Gölbaşı. A computer model learned from {n} land adverts "
    "how the price depends on the place, the zoning, the size and what is nearby.":
        "Bu site, Gölbaşı'nın her yerindeki arazi fiyatını tahmin eder. Bir bilgisayar modeli; fiyatın konuma, imar "
        "durumuna, büyüklüğe ve yakındaki yerlere nasıl bağlı olduğunu {n} arazi ilanından öğrendi.",
    "Start here": "Buradan başlayın",
    "<b>Describe the parcel.</b> On the Value map page, choose its zoning and write its area in the white box.":
        "<b>Parseli tanımlayın.</b> Değer haritası sayfasındaki beyaz kutuda imar durumunu seçin ve alanı yazın.",
    "<b>Choose the place.</b> Click the map, or pick a mahalle in the Place box.":
        "<b>Konumu seçin.</b> Haritaya tıklayın veya Konum kutusundan bir mahalle seçin.",
    "<b>Read the estimate.</b> You see the price per m², the total price and the reasons for it.":
        "<b>Tahmini okuyun.</b> m² fiyatını, toplam fiyatı ve nedenlerini görürsünüz.",
    "<b>Check an advert.</b> Open Price check and write the asking price. The answer is Fair, Overpriced or Unfair.":
        "<b>Bir ilanı kontrol edin.</b> Fiyat kontrolü sayfasını açın ve istenen fiyatı yazın. Sonuç Makul, Fazla "
        "pahalı veya Makul değil olur.",
    "What the colours mean": "Renkler ne anlama gelir?",
    "A field (Tarla) of 1,000 m²": "1.000 m² tarla",
    "Villa land of 1,000 m²": "1.000 m² villa imarlı arsa",
    "The same field as a price index": "Aynı tarla, fiyat endeksi olarak",
    "District median: {v} TL/m²": "İlçe medyanı: {v} TL/m²",
    "District median: 100": "İlçe medyanı: 100",
    "<b>Colours show the order, numbers show the price.</b> On the price map the palest colour is always about the "
    "cheapest 10% of the district, and the darkest about the dearest 3%. So the field map and the villa map look "
    "alike, but the villa prices are much higher. Always read the numbers.":
        "<b>Renkler sıralamayı, sayılar fiyatı gösterir.</b> Fiyat haritasında en açık renk her zaman ilçenin yaklaşık "
        "en ucuz %10'luk, en koyu renk ise yaklaşık en pahalı %3'lük bölümüdür. Bu nedenle tarla ve villa haritaları "
        "birbirine benzer, ancak villa fiyatları çok daha yüksektir. Her zaman sayılara bakın.",
    "On the price index map, blue-green is cheaper than the district median and pink is dearer.":
        "Fiyat endeksi haritasında mavi-yeşil yerler ilçe medyanından ucuz, pembe yerler daha pahalıdır.",
    "What happens when you change something": "Bir şeyi değiştirdiğinizde ne olur?",
    "You change": "Değiştirdiğiniz",
    "What you see": "Gördüğünüz",
    "Do prices change?": "Fiyatlar değişir mi?",
    "Yes": "Evet",
    "No": "Hayır",
    "Zoning, area or More details": "İmar durumu, alan veya Diğer ayrıntılar",
    "Every price is estimated again. The numbers under the colours and the district median change.":
        "Bütün fiyatlar yeniden tahmin edilir. Renklerin altındaki sayılar ve ilçe medyanı değişir.",
    "A place or a click on the map": "Konum veya haritada tıklanan yer",
    "The pin moves there, and the estimate beside the map is for that place.":
        "İşaret oraya taşınır ve haritanın yanındaki tahmin o yer için gösterilir.",
    "The map compares each place with the district median, which is 100. A place with 200 costs twice as much.":
        "Harita her yeri ilçe medyanıyla (100) karşılaştırır. Endeksi 200 olan bir yer iki kat pahalıdır.",
    "A colour under the map": "Haritanın altındaki bir renk",
    "Only the places in that price class stay visible. Click it again to undo.":
        "Yalnızca o fiyat sınıfındaki yerler görünür kalır. Geri almak için yeniden tıklayın.",
    "The Listings switch": "İlanlar düğmesi",
    "The dots show or hide. Each dot is one of the adverts the model learned from.":
        "Noktalar görünür veya gizlenir. Her nokta, modelin öğrendiği ilanlardan biridir.",
    "Only the language changes.": "Yalnızca dil değişir.",
    "What each page does": "Her sayfa ne işe yarar?",
    "Shows the estimated price everywhere in the district, and explains the price of the place you choose.":
        "İlçenin her yerindeki tahminî fiyatı gösterir ve seçtiğiniz yerin fiyatını açıklar.",
    "Compares an asking price with the estimate. Fair is within 15%, Overpriced is more than 15% above, and Unfair "
    "is more than 15% below, so suspiciously cheap.":
        "İstenen fiyatı tahminle karşılaştırır. Makul: fark en fazla %15. Fazla pahalı: %15'ten fazla yüksek. Makul "
        "değil: %15'ten fazla düşük, yani şüphe uyandıracak kadar ucuz.",
    "Shows which places fit your budget, and the 10 with the best access to the city and services for their price.":
        "Bütçenize uyan yerleri ve fiyatına göre şehre ve hizmetlere erişimi en iyi 10 yeri gösterir.",
    "Tests what a new hospital, school, shop or road would do to the estimates. Here the colours show the change, "
    "not the price.":
        "Yeni bir hastane, okul, mağaza veya yolun tahminleri nasıl değiştireceğini dener. Burada renkler fiyatı değil,"
        " değişimi gösterir.",
    "Shows the real adverts behind the model, with filters. These are asking prices, not estimates.":
        "Modelin dayandığı gerçek ilanları filtrelerle gösterir. Bunlar tahmin değil, istenen fiyatlardır.",
    "Gives an estimate for every advert in your own file, and can train the model again with them.":
        "Kendi dosyanızdaki her ilan için tahmin verir ve modeli bu ilanlarla yeniden eğitebilir.",
    "Explains the data, the method and the accuracy, and has all the files to download.":
        "Veriyi, yöntemi ve doğruluğu açıklar; bütün dosyalar buradan indirilebilir.",
    "Words to know": "Bilinmesi gereken terimler",
    "Word": "Terim",
    "Meaning": "Anlamı",
    "The price of one square metre in Turkish lira.": "Bir metrekarenin Türk lirası cinsinden fiyatı.",
    "A neighbourhood or village.": "Yerleşim birimi; köyden mahalleye dönüşen yerler de dahildir.",
    "What the land may officially be used for. Tarla is a field. Villa and Konut are for houses.":
        "Arazinin resmî olarak ne için kullanılabileceği. Tarla tarım arazisidir; Villa ve Konut imarlı arsalara ev "
        "yapılabilir.",
    "How much floor area may be built. KAKS 0.20 on 1,000 m² allows 200 m².":
        "Yapılabilecek toplam inşaat alanının oranı. 1.000 m² arsada KAKS 0,20 ise 200 m² inşaat yapılabilir.",
    "The maximum building height in metres.": "Metre cinsinden en fazla bina yüksekliği.",
    "A shared title: several people own the land together.": "Arazinin birden fazla kişiye ait olduğu ortak tapu.",
    "Median": "Medyan",
    "The middle value: half of the district is cheaper, half is dearer.":
        "Ortadaki değer: ilçenin yarısı daha ucuz, yarısı daha pahalıdır.",
    "<b>Remember:</b> the model learned from asking prices, not final sale prices, and it cannot see everything "
    "about a parcel. Use the result as a first indication, not as an official valuation.":
        "<b>Unutmayın:</b> Model, gerçekleşen satış fiyatlarından değil, istenen fiyatlardan öğrendi ve bir parselin "
        "her özelliğini göremez. Sonucu resmî bir değerleme olarak değil, ilk fikir olarak kullanın.",
}
