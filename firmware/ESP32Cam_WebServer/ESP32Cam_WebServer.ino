#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiUdp.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include "esp_http_server.h"
#include <lwip/sockets.h>
#include <DHT.h>
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// Preferences (NVS storage for Wi-Fi credentials)
Preferences preferences;

// Global Wi-Fi State
String wifi_ssid = "POCO X3 NFC";
String wifi_password = "12345678";
bool is_connected = false;
bool is_ap_mode = false;

// UDP Broadcast Beacon for Network IP Discovery without PC
WiFiUDP udp;
const int udpPort = 8888;
unsigned long lastUdpBeacon = 0;

void sendUdpBeacon() {
    if (is_connected && (millis() - lastUdpBeacon > 3000)) {
        lastUdpBeacon = millis();
        udp.beginPacket(IPAddress(255, 255, 255, 255), udpPort);
        String msg = "ESP32-CAM:http://" + WiFi.localIP().toString();
        udp.print(msg);
        udp.endPacket();
    }
}

// AI THINKER ESP32-CAM Pin Map
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define LED_FLASH_GPIO    4

// Sensor Pin Definitions
#define DHT_PIN           15    // DHT22 output pin
#define MQ_PIN            13    // MQ-135 Gas sensor pin (ADC2 channel)

DHT dht(DHT_PIN, DHT22);

float lastTemp = NAN, lastHum = NAN;
int lastGas = -1;
unsigned long lastSensorRead = 0;
const unsigned long SENSOR_INTERVAL_MS = 30000;   // Read sensors every 30 seconds

httpd_handle_t camera_httpd = NULL;
httpd_handle_t stream_httpd = NULL;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// Helper to format float or return null string
String numOrNull(float v, int decimals) {
    return isnan(v) ? String("null") : String(v, decimals);
}

// Read DHT22 and MQ-135 sensors with ADC2 Wi-Fi protection
void readSensors() {
    // 1. Read DHT22 Temperature and Humidity
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (!isnan(t)) lastTemp = t;
    if (!isnan(h)) lastHum = h;

    // 2. Read MQ-135 Gas sensor on ADC2 (requires brief Wi-Fi pause for accuracy)
    bool wasConnected = (WiFi.status() == WL_CONNECTED);
    if (wasConnected) {
        WiFi.disconnect();
        WiFi.mode(WIFI_OFF);
        delay(50);
    }

    long sum = 0;
    for (int i = 0; i < 20; i++) {
        sum += analogRead(MQ_PIN);
        delay(5);
    }
    lastGas = sum / 20;

    // 3. Reconnect Wi-Fi
    if (wasConnected && !is_ap_mode) {
        WiFi.mode(WIFI_STA);
        WiFi.begin(wifi_ssid.c_str(), wifi_password.c_str());
        WiFi.setSleep(false);
        unsigned long start = millis();
        while (WiFi.status() != WL_CONNECTED && millis() - start < 10000) {
            delay(200);
        }
    } else if (is_ap_mode) {
        WiFi.mode(WIFI_AP);
        IPAddress apIP(192, 168, 4, 1);
        WiFi.softAPConfig(apIP, apIP, IPAddress(255, 255, 255, 0));
        WiFi.softAP("ESP32-CAM-Fruitbox", "12345678");
    }

    lastSensorRead = millis();
    Serial.printf("[Sensors] Temp: %.1f C | Hum: %.1f %% | Gas(raw): %d | Wi-Fi: %s\n",
                  lastTemp, lastHum, lastGas,
                  WiFi.status() == WL_CONNECTED ? "OK" : "DISCONNECTED");
}

// Load saved Wi-Fi credentials from NVS flash memory
void loadCredentials() {
    preferences.begin("wifi-config", true);
    String s = preferences.getString("ssid", "");
    String p = preferences.getString("password", "");
    preferences.end();

    if (s.length() > 0) {
        wifi_ssid = s;
        wifi_password = p;
        Serial.printf("[NVS] Loaded saved Wi-Fi SSID: '%s'\n", wifi_ssid.c_str());
    } else {
        Serial.printf("[NVS] No saved Wi-Fi found. Using default SSID: '%s'\n", wifi_ssid.c_str());
    }
}

// Save new Wi-Fi credentials to NVS flash memory
void saveCredentials(String s, String p) {
    preferences.begin("wifi-config", false);
    preferences.putString("ssid", s);
    preferences.putString("password", p);
    preferences.end();

    wifi_ssid = s;
    wifi_password = p;
    Serial.printf("[NVS] Saved new Wi-Fi SSID: '%s'\n", wifi_ssid.c_str());
}

// Check and execute incoming Serial CLI commands
void checkSerialCommands() {
    if (!Serial.available()) return;

    String input = Serial.readStringUntil('\n');
    input.trim();
    if (input.length() == 0) return;

    if (input.startsWith("SET_WIFI:")) {
        int firstColon = input.indexOf(':');
        int secondColon = input.indexOf(':', firstColon + 1);

        if (secondColon > firstColon) {
            String newSsid = input.substring(firstColon + 1, secondColon);
            String newPass = input.substring(secondColon + 1);
            saveCredentials(newSsid, newPass);
            Serial.println("[OK] Credentials updated! Rebooting...");
            delay(1000);
            ESP.restart();
        } else {
            Serial.println("[ERROR] Invalid format. Use: SET_WIFI:<ssid>:<password>");
        }
    } else if (input == "GET_WIFI") {
        Serial.printf("[INFO] Current SSID: '%s', IP: %s\n", wifi_ssid.c_str(), WiFi.localIP().toString().c_str());
    } else if (input == "READ_SENSORS") {
        readSensors();
    } else if (input == "REBOOT") {
        Serial.println("[OK] Rebooting ESP32-CAM...");
        delay(500);
        ESP.restart();
    }
}

// Sensor JSON handler for HTTP API
static esp_err_t sensors_handler(httpd_req_t *req) {
    String json = "{\"temperature\":" + numOrNull(lastTemp, 1) +
                  ",\"humidity\":" + numOrNull(lastHum, 1) +
                  ",\"gas_raw\":" + String(lastGas) +
                  ",\"age_ms\":" + String(millis() - lastSensorRead) + "}";
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_send(req, json.c_str(), json.length());
}

// Stream handler for live MJPEG video
static esp_err_t stream_handler(httpd_req_t *req) {
    camera_fb_t * fb = NULL;
    esp_err_t res = ESP_OK;
    size_t _jpg_buf_len = 0;
    uint8_t * _jpg_buf = NULL;
    char part_buf[128];

    res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
    if (res != ESP_OK) return res;

    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    while (true) {
        fb = esp_camera_fb_get();
        if (!fb) {
            Serial.println("Camera capture failed");
            res = ESP_FAIL;
        } else {
            if (fb->format != PIXFORMAT_JPEG) {
                bool jpeg_converted = frame2jpg(fb, 80, &_jpg_buf, &_jpg_buf_len);
                esp_camera_fb_return(fb);
                fb = NULL;
                if (!jpeg_converted) {
                    Serial.println("JPEG compression failed");
                    res = ESP_FAIL;
                }
            } else {
                _jpg_buf_len = fb->len;
                _jpg_buf = fb->buf;
            }
        }
        if (res != ESP_OK) break;

        size_t hlen = snprintf(part_buf, 128, _STREAM_PART, _jpg_buf_len);
        res = httpd_resp_send_chunk(req, part_buf, hlen);
        if (res == ESP_OK) {
            res = httpd_resp_send_chunk(req, (const char *)_jpg_buf, _jpg_buf_len);
        }
        if (res == ESP_OK) {
            res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
        }
        if (fb) {
            esp_camera_fb_return(fb);
            fb = NULL;
            _jpg_buf = NULL;
        } else if (_jpg_buf) {
            free(_jpg_buf);
            _jpg_buf = NULL;
        }
        if (res != ESP_OK) break;
    }
    return res;
}

// Single capture JPEG image handler
static esp_err_t capture_handler(httpd_req_t *req) {
    camera_fb_t * fb = NULL;
    esp_err_t res = ESP_OK;

    fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("Camera capture failed");
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }

    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    return res;
}

// Status handler
static esp_err_t status_handler(httpd_req_t *req) {
    String json = "{\"status\":\"online\",\"model\":\"ESP32-CAM\",\"ip\":\"" + WiFi.localIP().toString() + "\",\"ssid\":\"" + wifi_ssid + "\"}";
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_send(req, json.c_str(), json.length());
}

// Web UI Root Dashboard
static esp_err_t index_handler(httpd_req_t *req) {
    String html = "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                  "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                  "<title>Fruitbox ESP32-CAM Dashboard</title>"
                  "<style>body{font-family:Segoe UI,sans-serif;background:#0f172a;color:#f8fafc;text-align:center;padding:20px;margin:0}"
                  ".card{background:#1e293b;border-radius:12px;padding:20px;max-width:600px;margin:20px auto;box-shadow:0 4px 15px rgba(0,0,0,0.3)}"
                  "h1{color:#38bdf8;margin-bottom:5px}img{width:100%;max-width:480px;border-radius:8px;margin-top:15px;border:2px solid #334155}"
                  ".metric{display:inline-block;background:#0f172a;padding:12px 20px;border-radius:8px;margin:8px;font-size:1.1em;border:1px solid #334155}"
                  ".val{color:#10b981;font-weight:bold}</style></head><body>"
                  "<div class='card'><h1>🍎 Fruitbox Vision & Sensor Hub</h1>"
                  "<p style='color:#94a3b8'>ESP32-CAM + DHT22 + MQ-135 Gas Sensor</p>"
                  "<div><div class='metric'>Temp: <span class='val'>" + numOrNull(lastTemp, 1) + " &deg;C</span></div>"
                  "<div class='metric'>Humidity: <span class='val'>" + numOrNull(lastHum, 1) + " %</span></div>"
                  "<div class='metric'>Gas (raw): <span class='val'>" + String(lastGas) + "</span></div></div>"
                  "<h3>Live Camera Stream</h3><img src='/stream' alt='Live Stream'>"
                  "</div></body></html>";
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, html.c_str(), html.length());
}

void startCameraServer() {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = 80;

    httpd_uri_t index_uri = { .uri = "/", .method = HTTP_GET, .handler = index_handler, .user_ctx = NULL };
    httpd_uri_t capture_uri = { .uri = "/capture", .method = HTTP_GET, .handler = capture_handler, .user_ctx = NULL };
    httpd_uri_t status_uri = { .uri = "/status", .method = HTTP_GET, .handler = status_handler, .user_ctx = NULL };
    httpd_uri_t sensors_uri = { .uri = "/sensors", .method = HTTP_GET, .handler = sensors_handler, .user_ctx = NULL };
    httpd_uri_t data_uri = { .uri = "/data", .method = HTTP_GET, .handler = sensors_handler, .user_ctx = NULL };

    if (httpd_start(&camera_httpd, &config) == ESP_OK) {
        httpd_register_uri_handler(camera_httpd, &index_uri);
        httpd_register_uri_handler(camera_httpd, &capture_uri);
        httpd_register_uri_handler(camera_httpd, &status_uri);
        httpd_register_uri_handler(camera_httpd, &sensors_uri);
        httpd_register_uri_handler(camera_httpd, &data_uri);
    }

    config.server_port = 81;
    config.ctrl_port = 32769;
    httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };

    if (httpd_start(&stream_httpd, &config) == ESP_OK) {
        httpd_register_uri_handler(stream_httpd, &stream_uri);
    }
}

void setup() {
    WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);   // Disable brownout detector
    Serial.begin(115200);
    delay(1000);
    Serial.println("\n=== Fruitbox High-FPS ESP32-CAM Vision & Sensor Firmware v2.2.0 ===");

    pinMode(LED_FLASH_GPIO, OUTPUT);
    digitalWrite(LED_FLASH_GPIO, LOW);

    dht.begin();
    loadCredentials();

    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;
    config.pin_sscb_sda = SIOD_GPIO_NUM;
    config.pin_sscb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;
    config.grab_mode = CAMERA_GRAB_LATEST;
    config.fb_location = CAMERA_FB_IN_PSRAM;

    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 12;
    config.fb_count = 2;

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        Serial.printf("Camera init failed with error 0x%x\n", err);
        return;
    }

    sensor_t * s = esp_camera_sensor_get();
    if (s && s->id.PID == OV2640_PID) {
        s->set_vflip(s, 1);
    }

    WiFi.mode(WIFI_STA);
    WiFi.begin(wifi_ssid.c_str(), wifi_password.c_str());
    Serial.printf("Connecting to Wi-Fi '%s'...", wifi_ssid.c_str());

    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 30) {
        delay(500);
        Serial.print(".");
        checkSerialCommands();
        attempts++;
    }

    if (WiFi.status() == WL_CONNECTED) {
        is_connected = true;
        is_ap_mode = false;
        Serial.println("\n[Wi-Fi Connected!]");
        Serial.print("Camera Stream: http://");
        Serial.print(WiFi.localIP());
        Serial.println(":81/stream");
        Serial.print("Sensors API: http://");
        Serial.print(WiFi.localIP());
        Serial.println("/sensors");

        if (MDNS.begin("esp32-cam")) {
            Serial.println("mDNS started! Access at: http://esp32-cam.local");
        }
    } else {
        is_connected = true;
        is_ap_mode = true;
        Serial.println("\n[Station Mode Unavailable - Launching Direct Access Point Hotspot Mode]");
        
        WiFi.disconnect();
        WiFi.mode(WIFI_AP);
        IPAddress apIP(192, 168, 4, 1);
        WiFi.softAPConfig(apIP, apIP, IPAddress(255, 255, 255, 0));
        WiFi.softAP("ESP32-CAM-Fruitbox", "12345678");

        Serial.println("[AP Hotspot Active!] Connect Wi-Fi to 'ESP32-CAM-Fruitbox' (pass: 12345678)");
        Serial.println("Camera Stream: http://192.168.4.1:81/stream");
        Serial.println("Sensors API: http://192.168.4.1/sensors");
    }

    startCameraServer();
    readSensors();
}

void loop() {
    checkSerialCommands();
    sendUdpBeacon();

    if (millis() - lastSensorRead > SENSOR_INTERVAL_MS) {
        readSensors();
    }
    delay(50);
}
