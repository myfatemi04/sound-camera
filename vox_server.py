import pyaudio
import socket
import threading
# import traceback
import sys
import picamera
import picamera.array
import cv2
import numpy as np
import select

running = False
connections = []
energies = [0] * 513
signals_to_send = []

def get_sample_locations(theta_granularity, phi_granularity, include_only_top_hemisphere=True):
    """
    Chooses the places to check for a sound.
    """
    
    radius = 1
    theta_step = np.pi / theta_granularity
    phi_step = (2 * np.pi) / phi_granularity
    
    xyz_coordinates = []
    
    for theta in np.arange(0, (np.pi / 2 if include_only_top_hemisphere else np.pi) + theta_step, theta_step):
        for phi in np.arange(0, 2 * np.pi, phi_step):
            xyz_coordinates.append((
                radius * np.sin(theta) * np.cos(phi),
                radius * np.sin(theta) * np.sin(phi),
                radius * np.cos(theta)
            ))
            
            if theta == 0 or theta == np.pi:
                break
        
    return xyz_coordinates

def listen_for_sockets(port):
    global connections

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        print("Listening on ::" + str(port))
        s.bind(('', port))
        s.listen(5)
        
        while running:
            conn, addr = s.accept()
            conn.setblocking(False)
            connections.append((conn, addr))
            print("Received connection from", addr)

def display_camera(locations, energies):
    global running
    
    cv2.startWindowThread()
    cap = cv2.VideoCapture(0)
    while running:
        ret, image = cap.read()

        for i in range(513):
            x,y,z = locations[i]
            e = energies[i] / 256
            if e > 0:
                cv2.circle(
                    image,
                    (
                        int(x * 240) + image.shape[1] // 2,
                        int(y * 240) + image.shape[0] // 2
                    ),
                    5 + int(e * 10),
                    (0, 0, 255),
                    -1
        )
        
        cv2.imshow('Video Stream', image)
        
        if cv2.waitKey(1) == ord('q'):
            running = False
            break
    
    cv2.destroyAllWindows()
    cv2.waitKey(1)

def energy_reader():
    global energies
    
    while running:
        read_sockets, write_sockets, error_sockets = select.select(connections, [], [])
        
        if len(read_sockets) == 0:
            continue
        else:
            conn = read_sockets[0]
        
            energies_bytes = b''
            while len(energies_bytes) < 513 * 2:
                read = conn.recv(min(1024, 513 * 2 - len(energies_bytes)))
                if len(read) == 0:
                    print("Client disconnected")
                
                energies_bytes += read
            
            if not closed:
                for i in range(513):
                    energies[i] = (int.from_bytes(energies_bytes[i * 2:i * 2 + 1], 'big', signed=False))

def sound_sender():
    global signals_to_send, connections
    
    while running:
        n_signals_read = 0
        while n_signals_read < len(signals_to_send):
            data = signals_to_send[n_signals_read]
            
            for conn, addr in connections:
                try:
                    conn.sendall(data)
                    print("Sent packet.")
                except Exception as e:
                    print(e)
                    continue
            
            ready_to_read, ready_to_write, in_error = select.select([conn for (conn, _) in connections], [], [], 0)
            # print(ready_to_read, ready_to_write, in_error)
            
            # if len(ready_to_write) == 0:
            #     print("None are ready to write.")
            #     break
            
            # for conn in ready_to_write:
            #     conn.sendall(data)
            
            # if len(in_error) > 0:
            #     connections = [c for c in connections if c[0] not in in_error]
                
            n_signals_read += 1
        
        signals_to_send = signals_to_send[n_signals_read:]
        
def main():
    port = 12346
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except:
            print("Usage: python3 vox_server.py [port]")
            print(" - port: the port for the server to listen on (default 12345)")
            return

    RESPEAKER_RATE = 48000
    RESPEAKER_CHANNELS = 8 
    RESPEAKER_WIDTH = 2
    # run getDeviceInfo.py to get index
    # refer to input device id
    RESPEAKER_INDEX = 1
    CHUNK = 1024 * 2

    global running, connections, energies, signals_to_send
    connections = []
    running = True

    locs = get_sample_locations(32, 32)

    socket_listener_thread = threading.Thread(target=listen_for_sockets, args=(port,))
    socket_listener_thread.start()

    camera_display_thread = threading.Thread(target=display_camera, args=(locs, energies))
    camera_display_thread.start()
    
    energy_reading_thread = threading.Thread(target=energy_reader)
    energy_reading_thread.start()
    
    sound_sending_thread = threading.Thread(target=sound_sender)
    sound_sending_thread.start()

    p = pyaudio.PyAudio()

    info = p.get_host_api_info_by_index(0)
    numdevices = info.get('deviceCount')
        
    for i in range(0, numdevices):
        dev = p.get_device_info_by_host_api_device_index(0, i)
        if dev.get('maxInputChannels') > 0:
            if 'seeed' in dev.get('name'):
                print("Located seeed device index:", i)
                RESPEAKER_INDEX = i
                break

    stream = p.open(
            rate=RESPEAKER_RATE,
            format=p.get_format_from_width(RESPEAKER_WIDTH),
            channels=RESPEAKER_CHANNELS,
            input=True,
            input_device_index=RESPEAKER_INDEX,
            frames_per_buffer=CHUNK * 4,
        )

    print("Recording.")

    total_bytes = 0
    total_chunks = 0

    try:
        while running:
            try:
                if stream.get_read_available() < CHUNK:
                    continue
                
                # print("Before", stream.get_read_available())
                data = stream.read(CHUNK)
                # print("After", stream.get_read_available(), len(data))
            except:
                print("OVERFLOW!")
                break
            
            total_chunks += 1
            total_bytes += len(data)
            
            # print(f"Read {total_chunks} chunks; {total_bytes} bytes", end='\r')
            
            signals_to_send.append(data)

    except KeyboardInterrupt:
        print("Interrupted; stopping.")

    running = False
    
    socket_listener_thread.join(timeout=1)
    camera_display_thread.join(timeout=1)
    energy_reading_thread.join(timeout=1)
    sound_sending_thread.join(timeout=1)
    
    for connection, addr in connections:
        connection.close()

    print("* done recording")

    stream.stop_stream()
    stream.close()
    p.terminate()

if __name__ == "__main__":
    main()
