#include <Servo.h>

Servo laserServo;

const int SERVO_PIN = 9;
const int LASER_PIN = 7;
const int ESTOP_PIN = 2; // NC-kontakt GND ja D2 vahel (vajutamisel läheb HIGH-ks)

// Mehaanilised piirangud, et servo ei sõidaks üle serva
const int MIN_ANGLE = 85;
const int CENTER_ANGLE = 105;
const int MAX_ANGLE = 125;

// Viivitus (ms) pärast servo pööramist, enne kui laser süttib
const int SETTLE_DELAY_MS = 80;

// Vali režiim: true = servo test ja käiamise tsükkel, false = ootab Jetsoni käske
bool autoTestMode = false;

unsigned long lastSweepTime = 0;
int sweepStep = 0;

void setLaser(bool turnOn) {
  // Kui E-stop on aktiivne, hoiame laseri igal juhul väljas
  if (digitalRead(ESTOP_PIN) == HIGH) {
    digitalWrite(LASER_PIN, LOW);
    return;
  }
  digitalWrite(LASER_PIN, turnOn ? HIGH : LOW);
}

void moveAndAim(int angle, bool fireLaser) {
  int safeAngle = constrain(angle, MIN_ANGLE, MAX_ANGLE);

  // Kui E-stop on all, kustuta laser ja ära lase laserit süüdata
  if (digitalRead(ESTOP_PIN) == HIGH) {
    setLaser(false);
    laserServo.write(safeAngle);
    return;
  }

  // Liigutamise ajal hoiame laseri väljas, et joon ei tõmbaks üle vahepealsete punktide
  setLaser(false);
  laserServo.write(safeAngle);
  delay(SETTLE_DELAY_MS);

  if (fireLaser) {
    setLaser(true);
  }
}

void runServoTestSweep() {
  unsigned long now = millis();
  if (now - lastSweepTime < 1200) {
    return;
  }
  lastSweepTime = now;

  // Käib läbi: keskele -> vasakule -> keskele -> paremale -> keskele
  switch (sweepStep % 5) {
    case 0:
      moveAndAim(CENTER_ANGLE, false);
      Serial.print("TEST: ");
      Serial.print(CENTER_ANGLE);
      Serial.println(" deg (keskel), laser OFF");
      break;
    case 1:
      moveAndAim(MIN_ANGLE, false);
      Serial.print("TEST: ");
      Serial.print(MIN_ANGLE);
      Serial.println(" deg, laser OFF");
      break;
    case 2:
      moveAndAim(CENTER_ANGLE, false);
      Serial.print("TEST: ");
      Serial.print(CENTER_ANGLE);
      Serial.println(" deg (keskel), laser OFF");
      break;
    case 3:
      moveAndAim(MAX_ANGLE, false);
      Serial.print("TEST: ");
      Serial.print(MAX_ANGLE);
      Serial.println(" deg, laser OFF");
      break;
    case 4:
      moveAndAim(CENTER_ANGLE, false);
      Serial.print("TEST: ");
      Serial.print(CENTER_ANGLE);
      Serial.println(" deg (keskel), laser OFF");
      break;
  }
  sweepStep++;
}

void setup() {
  Serial.begin(115200);

  pinMode(LASER_PIN, OUTPUT);
  digitalWrite(LASER_PIN, LOW);

  pinMode(ESTOP_PIN, INPUT_PULLUP);

  laserServo.attach(SERVO_PIN);
  laserServo.write(CENTER_ANGLE);
  delay(500);

  Serial.println("READY. Käsud: MODE:TEST | MODE:SERIAL | ANGLE,LASER (nt 85,1)");
}

void loop() {
  // 1. E-stop kontroll igal tsüklil
  if (digitalRead(ESTOP_PIN) == HIGH) {
    setLaser(false);
    Serial.println("ESTOP_ACTIVE");
    delay(150);
    return;
  }

  // 2. Loe käske Serial Monitorist või Jetsonilt
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();

    if (line.equalsIgnoreCase("MODE:TEST")) {
      autoTestMode = true;
      setLaser(false);
      Serial.println("OK:MODE:TEST");
    } else if (line.equalsIgnoreCase("MODE:SERIAL")) {
      autoTestMode = false;
      setLaser(false);
      moveAndAim(CENTER_ANGLE, false);
      Serial.println("OK:MODE:SERIAL");
    } else {
      int commaIdx = line.indexOf(',');
      if (commaIdx > 0) {
        autoTestMode = false; // Käsitsi/Jetsoni nurgakäsk lülitab automaatse käiamise välja
        int targetAngle = line.substring(0, commaIdx).toInt();
        int laserCmd = line.substring(commaIdx + 1).toInt();

        moveAndAim(targetAngle, laserCmd == 1);

        Serial.print("OK:");
        Serial.print(constrain(targetAngle, MIN_ANGLE, MAX_ANGLE));
        Serial.print(",");
        Serial.println(laserCmd == 1 ? 1 : 0);
      }
    }
  }

  // 3. Kui automaatne testrežiim on sees, käia servot
  if (autoTestMode) {
    runServoTestSweep();
  }
}