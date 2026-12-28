class Relation:
    
    #####################################################################
    """ Initialization """
    
    def __init__(self, W, wtype, wlb, wub, causal_index, effect_index): 
        """ Constructor """
        self.__W = W
        self.__wtype = wtype # type of weight
        self.__wlb = wlb # lower bound of weight
        self.__wub = wub # upper bound of weight
        self.__i = causal_index 
        self.__j = effect_index
         
    #####################################################################
    """ Attributes """
    
    @property
    def causalityDegree(self):
        return self.__W[self.__i, self.__j]
    
    @causalityDegree.setter
    def causalityDegree(self, new_value):
        """ check and set causality degree """
        # causality degree must be float in [-1,1]
        
        if (type(new_value)==int):
            # convert from int to float:
            new_value = float(new_value)
            
        if (type(new_value)==float):
            if self.__wtype == "binary":
                if new_value == -1 or 0 or 1:
                    self.__W[self.__i, self.__j]=new_value
                else:
                    raise Exception('Value Error: Causality degree must be in {-1, 0, 1}.')
            elif self.__wtype == "fuzzy":
                if self.__wlb <= new_value <= self.__wub:
                    self.__W[self.__i, self.__j]=new_value
                else:
                    raise Exception(f'Value Error: Causality degree must be in the renge [{self.__wlb}, {self.__wub}].')
        else:
            raise Exception('Type Error: Causality degree must be float.')
    
    
    #################################################################
    """ Monitoring """
    
    def Print(self):
        print('Relation:')
        print('\tindices: (', self.__i, ',', self.__j, ')')
        print('\causality degree: ', self.CausalityDegree)
        
        