"""
Fruitbox Mobile App Helper Tool
Prints local IP address, mobile URLs, and QR code for instant smartphone access.
"""
import socket
import sys

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def main():
    local_ip = get_local_ip()
    print("=" * 60)
    print(" 📱 FRUITBOX MOBILE APP ACCESS HELPER")
    print("=" * 60)
    print(f"\n1. Connect your smartphone to the SAME Wi-Fi network as this PC.")
    print(f"\n2. Open your mobile browser (Chrome / Safari) and type:\n")
    print(f"   👉  http://{local_ip}:5000/mobile\n")
    print("3. To install it as an App on your phone home screen:")
    print("   • Android (Chrome): Tap 3 dots (top-right) -> 'Add to Home screen'")
    print("   • iPhone (Safari): Tap Share icon (bottom) -> 'Add to Home Screen'\n")
    print("=" * 60)

if __name__ == "__main__":
    main()
