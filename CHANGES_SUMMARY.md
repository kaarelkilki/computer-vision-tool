# Muudatuste Kokkuvõte

## Loodud 6 Uut Skripti

### 1. `measure_fps_and_latency.py`
- **Eesmärk:** Mõõta FPS (nõue ≥ 25 FPS) ja viivituse jaotus etappide kaupa
- **Väljund:** CSV-fail `fps_and_latency.csv` iga kaadri timinguga + statistika konsooli
- **Kasutus:**
  ```bash
  python measure_fps_and_latency.py --source video.mp4 --frames 100 --csv fps.csv
  python measure_fps_and_latency.py --source video.mp4 --frames 100 --csv fps_tensorrt.csv --use-tensorrt
  ```

### 2. `measure_detection_quality.py`
- **Eesmärk:** Interaktiivne analüüs tuvastamise vigade jaoks
- **Interaktiivsed Klahvid:**
  - **F** – Vale-positiivne (soil/stone/shadow detected as weed)
  - **N** – Vale-negatiivne (missed weed)
  - **H** – Õige hit (correctly detected weed)
  - **q** – Exit
- **Väljund:** CSV-fail `detection_quality.csv` vigade statistikaga
- **Kasutus:**
  ```bash
  python measure_detection_quality.py --video test_uniform.mp4 --condition uniform --csv quality.csv
  python measure_detection_quality.py --video test_harsh.mp4 --condition harsh --csv quality.csv
  python measure_detection_quality.py --video test_dim.mp4 --condition dim --csv quality.csv
  ```

### 3. `measure_servo_movement.py`
- **Eesmärk:** Mõõta servo reageerimisaega erinevate nurga vahemaade jaoks
- **Väljund:** CSV-fail `servo_movement_times.csv` servo timinguga + statistika
- **Kasutus:**
  ```bash
  python measure_servo_movement.py --laser-port /dev/ttyACM0 --csv servo_times.csv
  ```

### 4. `verify_safety_mechanism.py`
- **Eesmärk:** Testida käe/inimese tuvastuse järgi laseri väljaswitchimist ja E-stop nuppu
- **Interaktiivsed Klahvid:**
  - **A** – Activate laser (servo angle 100)
  - **E** – Simulate E-stop
  - **q** – Exit
- **Väljund:** CSV-fail `safety_verification.csv` ohutuse testidega
- **Kasutus:**
  ```bash
  python verify_safety_mechanism.py --laser-port /dev/ttyACM0 --video test_hand.mp4 --csv safety.csv
  ```

### 5. `generate_table_4_1.py`
- **Eesmärk:** Genereerida Tabel 4.1 (tuvastamise kvaliteet eri valgustingimustes)
- **Väljund:** CSV ja Markdown formaadis tabel
- **Kasutus:**
  ```bash
  python generate_table_4_1.py --quality-csv quality.csv --fps-csv fps.csv \
      --output-csv table_4_1.csv --output-md table_4_1.md
  ```

### 6. `run_all_tests.py`
- **Eesmärk:** Automaatne katsetamise juhtige – käitab kõik testid järjest
- **Väljund:** Testide kaust kõigi CSV ja Markdown failidega
- **Kasutus:**
  ```bash
  python run_all_tests.py --video-uniform test_uniform.mp4 --video-harsh test_harsh.mp4 \
      --video-dim test_dim.mp4 --video-safety test_hand.mp4 --laser-port /dev/ttyACM0 \
      --output-dir thesis_test_results
  ```

## Muudatused Olemasoleva Koodiga

### `detect_video.py`
- **Lisatud impordi:** `csv` moodul
- **Lisatud argument:** `--timing-csv` – CSV-fail viivituse andmete salvestamiseks
- **Lisatud ajas mõõtmine:**
  - `t_start_cycle` – tsükli algus
  - `t_capture` – pärast kaadri jäädvustamist
  - `t_safety_yolo` – pärast safety YOLO inferencet
  - `t_plant_yolo` – pärast plant YOLO inferencet
  - `t_weed_detection` – pärast weed detectioni
  - `t_end_cycle` – tsükli lõpp
- **Lisatud CSV salvestamine:** Iga kaadri kohta salvestatakse viivitused ja FPS
- **Lisatud lopu:** CSV-fail suletakse programmi lõpus

## Juhendid ja Dokumentatsioon

### `TESTING_GUIDE.md`
- Üksikasjalik juhis kolme katse kategooria jaoks
- Nõuete kontrollliste iga kategooria jaoks
- Integratsioon teesiga (peatükid 4.3.x)

### `TESTING_SUMMARY.md`
- Kokkuvõte loodud skriptide ja failide kohta
- CSV väljundite formaadid
- Nõuete kontrollliste

### `README.md`
- Lisatud kogu peatükk "🧪 Testing and Validation (Chapter 4.3)"
  - FPS ja viivitus mõõtmine
  - Tuvastamise kvaliteet eri valgustingimustes
  - Ohutusmooduli verifitseerimine
  - Automaatne katsetamise juhtige

## CSV Väljundite Formaadid

### fps_and_latency.csv
```
frame_number,timestamp_utc,time_capture_ms,time_safety_yolo_ms,time_plant_yolo_ms,time_weed_detection_ms,time_total_ms,fps
1,2026-12-11T...,12.34,45.67,23.45,34.56,116.02,8.62
```

### detection_quality.csv
```
timestamp_utc,video_file,condition,false_positives,false_negatives,hits,total_errors,false_positive_frames,false_negative_frames,hit_frames
2026-12-11T...,test_uniform.mp4,uniform,2,1,15,3,45;67,89,1;5;10;15;25
```

### servo_movement_times.csv
```
timestamp_utc,start_angle,end_angle,distance_degrees,movement_time_ms,iteration
2026-12-11T...,100,105,5,245.34,1
```

### safety_verification.csv
```
laser_activated_frame,danger_detected_frame,laser_off_frame,latency_frames,estop_pressed
5,8,9,1,true
```

### table_4_1.csv
```
Valgustingimus,Keskmine FPS,Vale-positiivsed,Vale-negatiivsed,Kartuli tabamused
Ühtlane valgus,28.5,2,1,15
Teravad varjud,26.3,5,3,12
Hämar/lisavalgus,24.8,8,6,8
```

## Kasutamise Näited

### Näide 1: Lihtsalt FPS mõõtmine
```bash
python measure_fps_and_latency.py --source kaamerpideo.mp4 --frames 100 --csv fps_tulemused.csv
```

### Näide 2: Tuvastamise kvaliteet kolmes valgustingimuses
```bash
# Ühtlane valgus
python measure_detection_quality.py --video uniform_test.mp4 --condition uniform --csv quality.csv

# Teravad varjud
python measure_detection_quality.py --video harsh_test.mp4 --condition harsh --csv quality.csv

# Hämar/lisavalgus
python measure_detection_quality.py --video dim_test.mp4 --condition dim --csv quality.csv

# Genereeri Tabel 4.1
python generate_table_4_1.py --quality-csv quality.csv --fps-csv fps_tulemused.csv \
    --output-csv table_4_1.csv --output-md table_4_1.md
```

### Näide 3: Ohutusmooduli verifitseerimine
```bash
python verify_safety_mechanism.py --laser-port /dev/ttyACM0 --video safety_test.mp4 --csv safety.csv
```

### Näide 4: Automaatne juhtige (kõik testid)
```bash
python run_all_tests.py \
    --video-uniform uniform_test.mp4 \
    --video-harsh harsh_test.mp4 \
    --video-dim dim_test.mp4 \
    --video-safety safety_test.mp4 \
    --laser-port /dev/ttyACM0 \
    --output-dir thesis_test_results
```

### Näide 5: Kasutage detect_video.py viivituste logimiseks
```bash
# Käivita detect_video.py timingude logimisega
python detect_video.py --source kaamerapideo.mp4 --timing-csv timing_results.csv
```

## Eeldused ja Nõuded

- Python 3.8+
- OpenCV 4.6+
- ultralytics (YOLO)
- numpy
- pyserial (optional, laser testide jaoks)

## Nõuete Kontrollliste

### FPS ja viivitus ✓
- Average FPS ≥ 25 FPS?
- Average total latency ≤ 100 ms?

### Tuvastamise kvaliteet ✓
- Uniform, harsh, dim valgus testitud?
- Vale-positiivsed/negatiivsed märgitud?
- Servo liikumisaeg mõõdetud?

### Ohutusmoodul ✓
- Käe tuvastus: laser välja < 1 kaadri jooksul?
- E-stop: laseri/servo toide katkeb koheselt?
- Taasalustamine: nõutakse uut lähtestamist?

## Integratsioon Teesiga

- Peatükk 4.3.2: Kasuta `fps_and_latency.csv` andmeid
- Peatükk 4.3.1: Kasuta Tabel 4.1 (`table_4_1.md`)
- Peatükk 4.3.4: Lisa "Ohutusmehhanismide toimimine" alapeatükk `safety_verification.csv` andmetega
