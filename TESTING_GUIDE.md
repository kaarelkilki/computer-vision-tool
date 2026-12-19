# Katsetamise juhised

Kolme katsesarja koondkirjeldus.

## 1. FPS ja viivitus (peatükk 4.3.2)

### Eesmärk
Mõõta:
- Keskmine, minimaalne ja maksimaalne **FPS** (nõue: ≥ 25 FPS)
- **Kogu süsteemi viivitus** (nõue: ≤ 100 ms) etappidega jagatult:
  - Pildihõive + eeltöötlus
  - YOLO safety inference (inimese/looma tuvastamine)
  - YOLO plant inference (kartulitaime tuvastamine)
  - Umbrohutuvastus (greenery mask + contours)

### Kuidas teha
```bash
# FP32 mudel (CPU võib olla aeglane)
python measure_fps_and_latency.py --source video.mp4 --frames 100 --csv fps_fp32.csv

# TensorRT mudel (kiirne, TensorRT kasutades GPU-d)
python measure_fps_and_latency.py --source video.mp4 --frames 100 --csv fps_tensorrt.csv --use-tensorrt

# Kõigi kolme resolutsiooni mõõtmine ühe käivitusega (100 kaadrit iga resolutsiooni kohta)
python measure_fps_and_latency.py --source 0 \
  --resolutions 640x480,1280x720,1920x1200 --frames 100 \
  --csv fps_tensorrt_resolutions.csv --use-tensorrt
```

`--frames` näitab iga resolutsiooni kohta töödeldavate kaadrite arvu. Tulemused
kirjutatakse ühte CSV-faili ja konsoolis kuvatakse eraldi kokkuvõte iga
resolutsiooni kohta. Kaameradraiver ei pruugi kõiki küsitud resolutsioone toetada,
seega kontrolli väljundist tegelikku sisendresolutsiooni. Videofaili puhul kasuta
soovitud resolutsiooniga algset salvestist; fail mõõdetakse loomulikus
resolutsioonis. FPS-i mõõtmine sisaldab ka kaadri lugemist/dekodeerimist.
CSV-faili igal real on kirjas küsitud ja tegelik resolutsioon.

Joonise genereerimiseks:
```bash
python generate_resolution_comparison.py
```
Joonis salvestatakse faili `plots/fps_resolution_comparison.png`. Esimene kaader
jäetakse igast resolutsioonist välja, sest see sisaldab mudeli käivituse mõju.

### Tulemused
CSV-fail sisaldab iga kaadri kohta:
- FPS
- Iga etapi viivitus millisekundites
- Kokku viivitus
- Kaadri laius ja kõrgus

Statiştika (mean, min, max) on välja trükitud konsooli lõpus.

**Nõue täidetud?**
- Average FPS ≥ 25? ✓/✗
- Average total latency ≤ 100 ms? ✓/✗

---

## 2. Tuvastamise kvaliteet eri valgustingimustes (Tabel 4.1, peatükk 4.3.1)

### Eesmärk
Testida tuvastust kolmes valgustingimuses ja logida:
- **Vale-positiivsed** (mullatükk/kivi/vari märgiti umbrohuks)
- **Vale-negatiivsed** (umber jäi märkamata)
- **Kartuli tabamused** (mitu korda sihitakse kartulitaime)

### Kuidas teha: Kolm videot

#### Etapp 1: Vale-positiivsete/negatiivsete tuvastamine
```bash
# Ühtlane valgus
python measure_detection_quality.py --video test_uniform.mp4 --condition uniform --csv quality.csv

# Teravad varjud / harsh light
python measure_detection_quality.py --video test_harsh.mp4 --condition harsh --csv quality.csv

# Hämar / lisavalgus
python measure_detection_quality.py --video test_dim.mp4 --condition dim --csv quality.csv
```

Iga käsu käivitamise ajal:
- Vaata videot
- Vajuta **F** kui näed vale-positiivseid (soil, stone, shadow detected as weed)
- Vajuta **N** kui näed vale-negatiivseid (weed missed)
- Vajuta **H** kui näed õiget tuvastust (hit - weed correctly targeted)
- Vajuta **q** lõpetamiseks

#### Etapp 2: Servo liikumisaja mõõtmine

Kasuta telefoni aegluubis videot (240 FPS) või AR0234 kaamerat (30 FPS):

```bash
# Mõõda servo liikumisaega
python measure_servo_movement.py --laser-port /dev/ttyACM0 --csv servo_times.csv

# Testi ainult liikumist 100° -> 110°, ühe kordusega
python measure_servo_movement.py --laser-port /dev/ttyACM0 \
  --angle 110 --iterations 1 --csv servo_110.csv
```

`--angle` määrab lõppnurga vahemikus 85–125° (v.a algnurk 100°).
Vaikimisi tehakse 10 kordust. Iga käivitus kirjutab CSV-faili üle, seega kasuta
eraldi failinimesid. Servo toide võib jääda sisselülitatuks ka pärast skripti
lõppu; muunduri ülekuumenemisel lõpeta katse ja lahuta toide.

Servo liikumisaeg (ms) → kaadrid:
- 30 FPS: jaota 33.3 ms-ga
- 240 FPS: jaota 4.17 ms-ga

#### Etapp 3: Tabeli 4.1 genereerimine

```bash
python generate_table_4_1.py --quality-csv quality.csv --fps-csv fps_and_latency.csv \
  --output-csv table_4_1.csv --output-md table_4_1.md
```

### Tabel 4.1 vorm

| Valgustingimus       | Keskmine FPS | Vale-positiivsed | Vale-negatiivsed | Kartuli tabamused |
|---|---|---|---|---|
| Ühtlane valgus       | XX.X | X | X | X |
| Teravad varjud       | XX.X | X | X | X |
| Hämar / lisavalgus   | XX.X | X | X | X |

---

## 3. Ohutusmooduli verifitseerimine (peatükk 4.3.4)

### Eesmärk
Testida:
1. **Käe/inimese tuvastus**: Kui käsi on kaadris, kas laser lülitub välja < 1 kaadri jooksul?
2. **E-stop nuppu**: Kas laseri ja servo toide katkevad koheselt?
3. **Taasalustamine**: Kas E-stopi releasimisel nõutakse uut lähtestamist?

### Kuidas teha

#### Etapp 1: Käe tuvastuse test

```bash
python verify_safety_mechanism.py --laser-port /dev/ttyACM0 --video test_hand.mp4 --csv safety.csv
```

Käes:
1. Vajuta **A** laseri aktiveerimiseks (angle 100)
2. Liiguta käsi kaadri sisse (safety detection peaks tööle)
3. Jälgi: Kas laser välja lülitus < 1 kaadri jooksul?

#### Etapp 2: E-stop test

Käivita skript uuesti:
```bash
python verify_safety_mechanism.py --laser-port /dev/ttyACM0 --video test_emergency.mp4 --csv safety.csv
```

Käes:
1. Vajuta **A** laseri aktiveerimiseks
2. Vajuta **E** E-stop simulatsioon
3. Vajuta Arduinol füüsiline E-stop nupp
4. Kontrolli logist:
   - `LASER OFF` - peaks nähtud olema
   - `ESTOP_ACTIVE` - peab tulnud olema

#### Etapp 3: Taasalustamine

E-stop releasimisel:
1. Kas laser jääb väljas?
2. Kas kood nõuab uut `--measure` kalibreerimist?
3. Kas servo käsklused blokeeritakse?

### Ohutusmooduli testitulemused

```
✓ PASS: Laser turned off within 1 frame of safety detection
✓ PASS: E-stop immediately cuts laser/servo power
✓ PASS: System requires re-arm after E-stop
```

---

## Kontrollliste

### FPS katse
- [ ] 100 kaadrit edukalt töödeldu
- [ ] FPS average ≥ 25?
- [ ] Total latency average ≤ 100 ms?
- [ ] CSV-fail salvestatud

### Tuvastamise kvaliteet
- [ ] Uniform valgus video testitud
- [ ] Harsh light video testitud
- [ ] Dim light video testitud
- [ ] Vale-positiivsed/negatiivsed märgitud
- [ ] Servo liikumisaeg mõõdetud
- [ ] Tabel 4.1 genereeritud

### Ohutusmoodul
- [ ] Käe tuvastus käivitab laseri väljaswitching
- [ ] E-stop nuppu testitud (füüsiliselt)
- [ ] Taasalustamine kontrollitud
- [ ] 5 kordustest tehtud
