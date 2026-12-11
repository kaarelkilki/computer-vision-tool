# Katsetamise Kokkuvõte

## Loodud Skriptid

Kolme katse kategooria jaoks loodud 6 uut Pythoni skripti:

### 1. **FPS ja viivitus mõõtmine** (`measure_fps_and_latency.py`)
- Mõõdab FPS (nõue: ≥ 25 FPS) ja viivituse jaotuse etappide kaupa
- Väljund: CSV-fail iga kaadri kohta + statistika
- Kasutus:
  ```bash
  python measure_fps_and_latency.py --source video.mp4 --frames 100 --csv fps_results.csv
  python measure_fps_and_latency.py --source video.mp4 --frames 100 --csv fps_tensorrt.csv --use-tensorrt
  ```

### 2. **Tuvastamise kvaliteet eri valgustingimustes** (`measure_detection_quality.py`)
- Interaktiivne analüüsi tööriist kolme valgustingimuse jaoks
- Logib vale-positiivseid (F), vale-negatiivseid (N), õigeid tabaseid (H)
- Väljund: CSV-fail vigase kaadrite frame numbrite ja statistikaga
- Kasutus:
  ```bash
  python measure_detection_quality.py --video test_uniform.mp4 --condition uniform --csv quality.csv
  python measure_detection_quality.py --video test_harsh.mp4 --condition harsh --csv quality.csv
  python measure_detection_quality.py --video test_dim.mp4 --condition dim --csv quality.csv
  ```

### 3. **Servo liikumisaja mõõtmine** (`measure_servo_movement.py`)
- Mõõdab servo reageerimisaega erinevate nurga vahemaade jaoks (5°, 10°, 20°, 25°)
- Väljund: CSV-fail servo liikumisaegade ja statistikaga
- Kasutus:
  ```bash
  python measure_servo_movement.py --laser-port /dev/ttyACM0 --csv servo_times.csv
  ```

### 4. **Ohutusmooduli verifitseerimine** (`verify_safety_mechanism.py`)
- Testib käe/inimese tuvastuse järgi laseri väljaswitchimist (< 1 kaader)
- Testib E-stopi nuppu (laseri/servo toide peaks katkema koheselt)
- Väljund: CSV-fail ohutuse testitude tulemustega
- Kasutus:
  ```bash
  python verify_safety_mechanism.py --laser-port /dev/ttyACM0 --video test_hand.mp4 --csv safety.csv
  ```

### 5. **Tabeli 4.1 genereerimine** (`generate_table_4_1.py`)
- Loob Tabeli 4.1 (tuvastamise kvaliteet eri valgustingimustes)
- Väljund: CSV ja Markdown formaadis tabel
- Kasutus:
  ```bash
  python generate_table_4_1.py --quality-csv quality.csv --fps-csv fps.csv --output-csv table_4_1.csv --output-md table_4_1.md
  ```

### 6. **Automaatne katsetamise juhtige** (`run_all_tests.py`)
- Käitab kõik kolm katsekategooriat järjest ja genereerib raportid
- Väljund: Testide tulemuste kaust kõigi CSV ja Markdown failidega
- Kasutus:
  ```bash
  python run_all_tests.py --video-uniform test_uniform.mp4 --video-harsh test_harsh.mp4 \
      --video-dim test_dim.mp4 --video-safety test_hand.mp4 --laser-port /dev/ttyACM0 \
      --output-dir thesis_test_results
  ```

## Juhendid

- **[TESTING_GUIDE.md](TESTING_GUIDE.md)** – Üksikasjalik juhis kõigi kolme katse kategooria jaoks
- **README.md** – Katsetamise otsuse lõigud lisatud (peatükid 4.3.2, 4.3.1, 4.3.4)

## CSV väljundid

### fps_and_latency.csv
```
frame_number,timestamp_utc,time_capture_ms,time_safety_yolo_ms,time_plant_yolo_ms,time_weed_detection_ms,time_total_ms,fps
1,...
```

### detection_quality.csv
```
timestamp_utc,video_file,condition,false_positives,false_negatives,hits,total_errors,false_positive_frames,false_negative_frames,hit_frames
...
```

### servo_movement_times.csv
```
timestamp_utc,start_angle,end_angle,distance_degrees,movement_time_ms,iteration
...
```

### safety_verification.csv
```
laser_activated_frame,danger_detected_frame,laser_off_frame,latency_frames,estop_pressed
...
```

### table_4_1.csv
```
Valgustingimus,Keskmine FPS,Vale-positiivsed,Vale-negatiivsed,Kartuli tabamused
Ühtlane valgus,XX.X,X,X,X
Teravad varjud,XX.X,X,X,X
Hämar/lisavalgus,XX.X,X,X,X
```

## Nõuete Kontrollliste

### FPS ja viivitus (peatükk 4.3.2)
- [ ] 100 kaadrit edukalt töödeldu
- [ ] FPS average ≥ 25 FPS? ✓/✗
- [ ] Total latency average ≤ 100 ms? ✓/✗
- [ ] CSV-fail salvestatud fps_and_latency.csv-na

### Tuvastamise kvaliteet eri valgustingimustes (Tabel 4.1, peatükk 4.3.1)
- [ ] Uniform valgus: video testitud ja frame numbrid märgitud
- [ ] Harsh light: video testitud ja frame numbrid märgitud
- [ ] Dim light: video testitud ja frame numbrid märgitud
- [ ] Servo liikumisaeg mõõdetud (optionaal, aga soovitatav)
- [ ] Tabel 4.1 genereeritud ja lahutusele lisatud

### Ohutusmooduli verifitseerimine (peatükk 4.3.4)
- [ ] Käe tuvastus: 5 kordustest tehtud
- [ ] Laser välja lülitus < 1 kaadri jooksul? ✓/✗
- [ ] E-stop nupp: füüsiliselt testitud
- [ ] Laseri/servo toide katkeb koheselt? ✓/✗
- [ ] Taasalustamine: nõutakse uut lähtestamist? ✓/✗
- [ ] CSV-fail salvestatud safety_verification.csv-na

## Integratsioon Teesiga (Peatükid 4.3.x)

### Peatükk 4.3.2 (FPS ja viivitus)
- Lisada tabel/joonistus fps_and_latency.csv andmetest:
  - FPS keskmine/min/max
  - Viivituse jaotus (kaadri jäädvustamine, safety YOLO, plant YOLO, weed detection)

### Peatükk 4.3.1 (Tuvastamise kvaliteet)
- Kasutada Tabel 4.1 (table_4_1.csv/table_4_1.md)
- Lisada kolm rida: uniform, harsh, dim
- Väljad: Keskmine FPS, vale-positiivsed, vale-negatiivsed, kartuli tabamused

### Peatükk 4.3.4 (Ohutusmoodul)
- Lisada uus alapeatükk "4.3.4 Ohutusmehhanismide toimimine"
- Tabeli/teksti dokumenteerida:
  - 5 käe tuvastuse testi tulemused (latentsus < 1 kaader?)
  - E-stopi testi tulemused (toide katkeb koheselt?)
  - Taasalustamise nõue (jah/ei)
