class Circular:
	def __init__(self, size, default=0):
		self.__values = [default] * size
		self.__i = 0
		self.history = []
	
	def add(self, item):
		prev = self.__values[self.__i % 10]
		self.__values[self.__i % 10] = item
		self.__i += 1
		self.history.append(item)
		
		return prev