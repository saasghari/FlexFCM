import numpy as np


class ThresholdFunctions:
    
    #####################################################################
    """ Initialization """
    
    def __init__(self, selected_function = ''):
        """ Constructor """
        
        if selected_function == '' :
            selected_function = 'identity'
        self.SetSelectedFunction(selected_function)
    
    ####################################################################
    """ Selected function services """
    
    
    def GetSelectedFunction(self):
        """ get selected threshold function """
        return self.__sfn
    
    
    def SetSelectedFunction(self, func_name):
        """ set selected threshold function """
        
        if func_name.lower() == 'identity' :
            self.__sfn = 'identity'
            self.__sf = self.Identity
        elif func_name.lower() == 'sigmoid' or 'logistic sigmoid' or 'ls' :
            self.__sfn = 'Sigmoid'
            self.__sf = self.Sigmoid
            self.__landa = 1
        
    selectedFunction = property(GetSelectedFunction, SetSelectedFunction)
    
    def Run(self, x):
        """ Run selected threshold function and retuen it's result. """
    
        return self.__sf(x)
    
    ####################################################################
    """ Functions """
    
    def Identity(self, x):
        """ Identity function """
        
        return x;
    
    #-----------------------------------<< Sigmoid >>-------------
    def Sigmoid(self, x, *landa):
        """ Logistic Sigmoid function """
        
        if len(landa)==0:
            l=self.__landa
        else:
            l=landa[0];
        return 1.0/(1+ np.exp(-(l * x)))
    
    @property
    def landa(self):
        return self.__landa
    
    @landa.setter
    def landa(self, new_value):
        self.__landa=new_value
    #-------------------------------<< end of Sigmoid >>---------    
        
    
    ####################################################################
    """ Monitoring """ 
    def Print(self):
        print('Threshold Function:', self.__sfn)
        
        
