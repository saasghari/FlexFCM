import numpy as np
from .ThresholdFunctions import ThresholdFunctions
from .InferenceRules import InferenceRules
from .Concept import Concept
from .Relation import Relation
import matplotlib.pyplot as plt

    
class FCM:
    
    #####################################################################
    """ Initialization """
    
    def __init__(self):
        """ Constructor """
        
        # data & config for concepts:
        self.__C = np.empty(shape=[0])
        self.__A = np.empty(shape=[0])
        self.__alb=0 # lower bound of activation level
        self.__aub=1 # upper bound of activation level
        
        # data & config for relations:
        self.__W = np.empty(shape=[0,0])
        self.__dsa = 0 # default self affection (values on main diameter of __W) 
        self.__wtype = "fuzzy" # type of weight
        self.__wlb = -1 # lower bound of weight
        self.__wub = 1 # upper bound of weight
        
        # config for FCM net:
        self.__it = 500
        
        self.__tf = ThresholdFunctions()
        self.__ir = InferenceRules(self)
        
        # history & statistics
        self.__hist_A = self.__A.copy()
        
        
        
    ####################################################################
    """ Concepts """
    
    def Concept(self, key):
        """ find concept. key = name or index """
        if (type(key)==int):
            if( 0 <= key < self.__C.shape[0]):
                index = key
            else: 
                raise Exception('Value Error: Index of concept invalid.')
        elif (type(key)==str):
            r = np.where(self.__C == key)
            index = r[0][0]
        else:
            raise Exception('Type Error: key must be int or string (index or name of concept)')
        c = Concept(self.__C, self.__A, self.__alb, self.__aub, index)
        return c
    
    def CreateNewConcept(self):
        self.__C = np.append(self.__C, 'new_concept')
        self.__A = np.append(self.__A, 0)
        r = self.__W.shape[0] 
        b = np.zeros((r,1))
        self.__W = np.hstack((self.__W, b))
        a = np.zeros((1,r+1))
        self.__W = np.vstack((self.__W, a))
        self.__W[r,r] = self.__dsa
        
        c=Concept(self.__C, self.__A, self.__alb, self.__aub, r)  
        return c
    
    def AddConcept(self, name, activation_level):
        """ add a concept to the FCM network """
        c=self.CreateNewConcept()
        c.name = name
        c.activationLevel = activation_level
        
        return c
    
    #----------------------------------------- << ALB >> -------
    def GetALB(self):
        """ get activation lower bound """
        return self.__alb
    
    def SetALB(self, new_value):
        """ set activation lower bound """
        
        # activation lower bound must be float 
        if (type(new_value)==int):
            # convert from int to float:
            new_value = float(new_value)
        if (type(new_value)==float):
            self.__alb = new_value
        else:
            raise Exception('Type Error: Activation lower bound must be float.')
     
    activationLowerBound = property(GetALB, SetALB)
    #-------------------------------------------------------------

    #---------------------------------------- << AUB >> -----------
    def GetAUB(self):
        """ get activation upper bound """
        return self.__aub
    
    def SetAUB(self, new_value):
        """ set activation upper bound """
        
        # activation upper bound must be float 
        if (type(new_value)==int):
            # convert from int to float:
            new_value = float(new_value)
        if (type(new_value)==float):
            self.__aub = new_value
        else:
            raise Exception('Type Error: Activation upper bound must be float.')
     
    activationLowerBound = property(GetAUB, SetAUB)
    #---------------------------------------------------------------    
    
    ####################################################################
    """ Cause and Effect Relationship """
    
    def Relation(self, causal, effect):
        """ find relatio from causal concept to effect concept """
        if (type(causal) != Concept):
            causal = self.Concept(causal)
        if (type(effect) != Concept):
            effect = self.Concept(effect)
        r = Relation(self.__W, self.__wtype, self.__wlb, self.__wub, causal.index, effect.index) 
        return r
    
    def EditRelation(self, causal, effect, causality_degree):
        """ set causality degree of a relation between two concepts. """
        r = self.Relation(causal,effect)
        r.causalityDegree = causality_degree
        
        
    def GetDefaultSelfAffection(self):
        return self.__dsa
    
    def SetDefaultSelfAffection(self, new_value):
        self.__dsa=new_value
        np.fill_diagonal(self.__W, new_value)

    defaultSelfAffection = property(GetDefaultSelfAffection, SetDefaultSelfAffection)
    
    #------------------------------------------- << WType >> -----------
    def GetWType(self):
        """ get weight type """
        return self.__wtype
    
    def SetWType(self, new_value):
        """ set weight type """
        
        # weight type must be "binary" or "fuzzy" 
        if new_value == "binary" or "fuzzy":
            self.__wtype = new_value
        else:
            raise Exception('Value Error: Weight type must be "binary" or "fuzzy".')
     
    weightType = property(GetWType, SetWType)
    #-------------------------------------------------------------------
    
    #--------------------------------------------- << WLB >> -----------
    def GetWLB(self):
        """ get weight lower bound """
        return self.__wlb
    
    def SetWLB(self, new_value):
        """ set weight lower bound """
        
        # weight lower bound must be float 
        if (type(new_value)==int):
            # convert from int to float:
            new_value = float(new_value)
        if (type(new_value)==float):
            self.__wlb = new_value
        else:
            raise Exception('Type Error: weight lower bound must be float.')
     
    weightLowerBound = property(GetWLB, SetWLB)
    #-------------------------------------------------------------------
    
    #--------------------------------------------- << WUB >> -----------
    def GetWUB(self):
        """ get weight upper bound """
        return self.__wub
    
    def SetWUB(self, new_value):
        """ set weight upper bound """
        
        # weight upper bound must be float 
        if (type(new_value)==int):
            # convert from int to float:
            new_value = float(new_value)
        if (type(new_value)==float):
            self.__wub = new_value
        else:
            raise Exception('Type Error: weight upper bound must be float.')
     
    weightUpperBound = property(GetWUB, SetWUB)
    #-------------------------------------------------------------------

    ####################################################################
    """ Threshold Function """
    
    @property
    def thresholdFunction(self):
        return self.__tf
    
    @thresholdFunction.setter
    def thresholdFunction(self, value):
        self.__tf.selectedFunction = value
        
    ####################################################################
    """ Inference Rule """

    @property
    def inferenceRule(self):
        return self.__ir
    
    @inferenceRule.setter
    def inferenceRule(self, value):
        self.__ir.selectedRule = value


    ####################################################################
    """ Execute """
        
    @property
    def iteration(self):
        return self.__it
    
    @iteration.setter
    def iteration(self, value):
        self.__it = value
    
    def Run(self):
        """ running loop for updating activation levels """
        self.__hist_A = self.__A.copy()
        for i in range(self.__it):
            self.__update()
            self.__hist_A = np.vstack((self.__hist_A, self.__A))
    
    def __update(self):
        """ executing inference rule and calculating new activation levels of nodes """
        self.__A = self.__ir.Run(self.__A, self.__W, self.__tf)

    ####################################################################
    """ Monitoring """
    
    def Print(self):
        print('C:', self.__C)
        print('A:', self.__A)
        print('W:\n', self.__W)
        print('DSA:', self.__dsa)
        print('TF:', self.__tf.selectedFunction)
        print('IR:', self.__ir.selectedRule)
    
    def Plot_ActivationLevel(self):
        x = range(self.__hist_A.shape[0])
        plt.title('Values of Concepts')
        for i in range(self.__hist_A.shape[1]):
            plt.plot(x, self.__hist_A[:,i], label = self.__C[i])
        plt.xlabel('cycles')
        plt.ylabel('activation level')
        plt.legend(loc='upper left', bbox_to_anchor=(1,1))
        plt.show()
        
