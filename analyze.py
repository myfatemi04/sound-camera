import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
import json
import re

while True:
	name, thres = input('Recording name and threshold: ').split(" ")
	thres = float(thres)
	with open('./recordings/' + name + '.json', 'r') as file:
		text = file.read()
		parts = re.split(r'(?<=\})\n(?=\{)', text)
		parsed_json_data = [json.loads(part) for part in parts]

	x_locations = []
	y_locations = []
	z_locations = []
	E=[]
	
	def add_src(max_e_src):
		x_locations.append(max_e_src['x'])
		y_locations.append(max_e_src['y'])
		z_locations.append(max_e_src['z'])
		E.append(max_e_src['E'])
        

	for part in parsed_json_data:
		# max_e_src = part['src'][0]
		for src in part['src']:
			# if src['E'] > max_e_src['E']:
			# 	max_e_src = src
			if src['E'] > thres:
				add_src(src)
		# add_src(max_e_src)
			
	fig = plt.figure()
	# ax = plt.axes()#projection='2d')
	# ax.scatter(x_locations, y_locations, c=E)
	ax = plt.axes(projection='3d')
	ax.scatter3D(x_locations, y_locations, z_locations, c=E)
	ax.set_xlim([-1, 1])
	ax.set_ylim([-1, 1])
	ax.set_zlim([-1, 1])
	plt.show()
