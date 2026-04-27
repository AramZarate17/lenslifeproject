#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <math.h>
#include <Adafruit_AMG88xx.h>

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "ECE140_WIFI.h"
#include "ECE140_MQTT.h"

#include "model_data.h"
#include "model_params.h"

#ifndef UCSD_USERNAME
#define UCSD_USERNAME ""
#endif
#ifndef UCSD_PASSWORD
#define UCSD_PASSWORD ""
#endif
#ifndef WIFI_SSID
#define WIFI_SSID ""
#endif
#ifndef NON_ENTERPRISE_WIFI_PASSWORD
#define NON_ENTERPRISE_WIFI_PASSWORD ""
#endif
#ifndef MQTT_TOPIC
#define MQTT_TOPIC "ece140a/ta7/aram"
#endif
#ifndef MQTT_CLIENT_ID
#define MQTT_CLIENT_ID ""
#endif

Adafruit_AMG88xx amg;
float pixels[64];

// MQTT
ECE140_MQTT* mqtt = nullptr;
bool continuous = false;
unsigned long lastPublishMs = 0;

// TFLM
tflite::MicroErrorReporter micro_error_reporter;
tflite::ErrorReporter* error_reporter = &micro_error_reporter;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

constexpr int kTensorArenaSize = 80 * 1024;
static uint8_t tensor_arena[kTensorArenaSize];

// Helpers
static float clampf(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

static float sigmoidf(float x) {
  if (x >= 0) {
    float z = expf(-x);
    return 1.0f / (1.0f + z);
  } else {
    float z = expf(x);
    return z / (1.0f + z);
  }
}

// Build JSON
static String buildReadingJson(const String& mac, float therm, const String& pred, float conf, float* px) {
  String s = "{";
  s += "\"mac_address\":\"" + mac + "\",";
  s += "\"thermistor\":" + String(therm, 2) + ",";
  s += "\"prediction\":\"" + pred + "\",";
  s += "\"confidence\":" + String(conf, 4) + ",";
  s += "\"pixels\":[";
  for (int i = 0; i < 64; i++) {
    s += String(px[i], 2);
    if (i < 63) s += ",";
  }
  s += "]}";
  return s;
}

// WiFi connect
static void connectWiFi() {
  WiFi.mode(WIFI_STA);

  const char* ssid = WIFI_SSID;
  const char* pass = NON_ENTERPRISE_WIFI_PASSWORD;

  Serial.print("[WiFi] SSID: ");
  Serial.println(ssid);

  WiFi.begin(ssid, pass);

  Serial.print("[WiFi] Connecting");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.print("[WiFi] Connected. IP=");
  Serial.println(WiFi.localIP());
  Serial.print("[ESP] MAC: ");
  Serial.println(WiFi.macAddress());
}

// feature extraction
static void extractFeatures76(float therm, float* px, float* out76) {
  float mn = px[0], mx = px[0], sum = 0.0f;
  for (int i = 0; i < 64; i++) {
    float d = px[i] - therm;
    out76[i] = d;
    if (d < mn) mn = d;
    if (d > mx) mx = d;
    sum += d;
  }
  float mean = sum / 64.0f;

  float var = 0.0f;
  for (int i = 0; i < 64; i++) {
    float diff = out76[i] - mean;
    var += diff * diff;
  }
  float std = sqrtf(var / 64.0f);
  float range = mx - mn;

  out76[64] = therm;
  out76[65] = mean;
  out76[66] = std;
  out76[67] = mn;
  out76[68] = mx;
  out76[69] = range;
  out76[70] = 0;
  out76[71] = 0;
  out76[72] = 0;
  out76[73] = 0;
  out76[74] = 0;
  out76[75] = 0;
}

// StandardScaler then quantize to int8 tensor
static void fillModelInputInt8(float* features76) {
  TfLiteTensor* input = interpreter->input(0);

  const float in_scale = input->params.scale;
  const int in_zero = input->params.zero_point;

  for (int i = 0; i < N_FEATURES; i++) {
    // standardize
    float z = (features76[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];

    int q = (int)lrintf(z / in_scale) + in_zero;
    if (q < -128) q = -128;
    if (q > 127) q = 127;

    input->data.int8[i] = (int8_t)q;
  }
}

static float readModelOutputProb() {
  TfLiteTensor* output = interpreter->output(0);

  const float out_scale = output->params.scale;
  const int out_zero = output->params.zero_point;

  int8_t q = output->data.int8[0];
  float y = ((int)q - out_zero) * out_scale;

  float prob;
  if (y < -0.05f || y > 1.05f) prob = sigmoidf(y);
  else prob = clampf(y, 0.0f, 1.0f);

  return prob;
}

//TFLM setup
static void setupModel() {
  model = tflite::GetModel(model_tflite);

  static tflite::AllOpsResolver resolver;
  interpreter = new tflite::MicroInterpreter(
      model,
      resolver,
      tensor_arena,
      kTensorArenaSize,
      error_reporter);

  interpreter->AllocateTensors();

  Serial.println("[TFLM] Model ready");
}

// Publish one reading
static void publishOne() {
  amg.readPixels(pixels);
  float therm = amg.readThermistor();

  float feats[76];
  extractFeatures76(therm, pixels, feats);
  fillModelInputInt8(feats);

  interpreter->Invoke();

  float conf = readModelOutputProb();
  String pred = (conf >= 0.5f) ? "PRESENT" : "EMPTY";

  Serial.print("[TFLM] therm=");
  Serial.print(therm);

  Serial.print(" conf=");
  Serial.print(conf);

  Serial.print(" pred=");
  Serial.println(pred);

  String payloadJson =
      buildReadingJson(WiFi.macAddress(), therm, pred, conf, pixels);
  mqtt->publishMessage("readings", payloadJson);
  Serial.println("[ESP] published reading");
}


// MQTT callback
static void onMqttMessage(char* topic, uint8_t* payload, unsigned int length) {
  String msg;
  for (unsigned int i = 0; i < length; i++)
    msg += (char)payload[i];
  msg.trim();
  msg.toLowerCase();

  Serial.print("[MQTT] topic: ");
  Serial.print(topic);
  Serial.print(" msg: ");
  Serial.println(msg);

  if (msg == "get_one") {

    continuous = false;
    publishOne();
  }

  else if (msg == "start_continuous") {

    continuous = true;

    Serial.println("[ESP] started continuous");
  }

  else if (msg == "stop") {

    continuous = false;

    Serial.println("[ESP] stopped continuous");
  }
}


// setup / loop
void setup() {
  Serial.begin(115200);
  delay(800);

  Wire.begin();
  if (!amg.begin()) {
    Serial.println("[AMG8833] Could not find sensor!");
    while (true) delay(1000);
  }
  Serial.println("[AMG8833] Ready");

  connectWiFi();

  setupModel();

  String clientId = String(MQTT_CLIENT_ID);
  if (clientId.length() == 0)
    clientId = "esp32-" + WiFi.macAddress();

  mqtt = new ECE140_MQTT(clientId, String(MQTT_TOPIC));

  while (!mqtt->connectToBroker()) {
    Serial.println("[MQTT] retry in 1s");
    delay(1000);
  }
  mqtt->setCallback(onMqttMessage);

  mqtt->subscribeTopic("command");
  Serial.print("[MQTT] Subscribed to: ");
  Serial.println(String(MQTT_TOPIC) + "/command");

  Serial.println("[ESP] Ready");
}

void loop() {
  mqtt->setCallback(onMqttMessage);
  mqtt->loop();

  if (continuous) {
    unsigned long now = millis();
    if (now - lastPublishMs >= 1000) {
      lastPublishMs = now;
      publishOne();
    }
  }

  delay(5);
}