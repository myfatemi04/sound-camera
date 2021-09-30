class Circular:
	def __init__(self, size, default=0):
		self.__values = [default] * size
		self.__i = 0
		self.size = size
		self.history = []
	
	def add(self, item):
		prev = self.__values[self.__i % self.size]
		self.__values[self.__i % self.size] = item
		self.__i += 1
		self.history.append(item)
		
		return prev

	def max(self):
		return max(self.__values)
	
	def max_amplitude(self):
		return max(v ** 2 for v in self.__values)