import socket

from av163 import AV163AnnotatedDataset, load_annotated_dataset_from_path

def publish_av163(dataset: AV163AnnotatedDataset, host: str, port: int):
	with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
		sock.bind((host, port))
		sock.listen()
		conn, addr = sock.accept()
		with conn:
			print('Connected by', addr)
			while True:
				data = conn.recv(1024)
				if not data:
					break
				
				print("Received data:", data)

			print('Disconnected by', addr)

def main():
	dataset = load_annotated_dataset_from_path('./av163_annotated/seq01-1p-0000', 'seq01-1p-0000')
	publish_av163(dataset, '192.168.0.13', 6000)

if __name__ == '__main__':
	main()
