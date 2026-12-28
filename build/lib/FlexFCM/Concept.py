class Concept:
    
    #####################################################################
    """ Initialization """
    
    def __init__(self, C, A, alb, aub, index): 
        """ Constructor """
        self.__C = C 
        self.__A = A 
        self.__i = int(index)
        self.__alb = alb # lower bound of activation level
        self.__aub = aub # upper bound of activation level
         
    #####################################################################
    """ Attributes """
    
    @property
    def name(self):
        return self.__C[self.__i]
    
    @name.setter
    def name(self, new_name):
        """ check and set name """
        # name must be string
        if (type(new_name)==str):
            self.__C[self.__i]=new_name
        else:
            raise Exception('Type Error: Name of concept must be string.')
    
    @property
    def activationLevel(self):
        return self.__A[self.__i]
    
    @activationLevel.setter
    def activationLevel(self, new_activation_level):
        """ check and set activation level """
        
        # activation level must be float 
        if (type(new_activation_level)==int):
            # convert from int to float:
            new_activation_level = float(new_activation_level)
            
        if (type(new_activation_level)==float):
            if(self.__alb<=new_activation_level<=self.__aub):
                self.__A[self.__i]=new_activation_level
            else:
                raise Exception(f'Value Error: Activation level of concept must be in range [{self.__alb}, {self.__aub}]')
        else:
            raise Exception('Type Error: Activation level of concept must be float.')
    
    @property
    def index(self):
        return self.__i
    
    #################################################################
    """ Monitoring """
    
    def Print(self):
        print('Concept:')
        print('\tname: ', self.__C[self.__i])
        print('\tactivation level: ', self.__A[self.__i])
        
        