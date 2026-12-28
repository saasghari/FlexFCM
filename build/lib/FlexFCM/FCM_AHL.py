import numpy as np
from .ThresholdFunctions import ThresholdFunctions
from .InferenceRules import InferenceRules
from .Concept import Concept
from .Relation import Relation
from .FCM import FCM
import math
import matplotlib.pyplot as plt



    
class FCM_AHL(FCM):
    
    #####################################################################
    """ Initialization """
    
    def __init__(self):
        """ Constructor """
        
        super().__init__() # call parent constructor
        super().SetDefaultSelfAffection(1)
        self.__adc = np.empty(shape=[0]) # ADC list: output concepts
        
        # cycle control
        self.__c = 0 # cycle number
        self.__M = 100 # total cycle number 
        
        # learning parameters:
        self.__gama = 0
        self.__hist_gama = np.array([0])
        self.__gamaType = 'constant'
        self.__eta = 0
        self.__hist_eta = np.array([0])
                # positive learning factors:
        self.__b1 = 0.02
        self.__landa1=0.2
        self.__b2 = 0
        self.__landa2 = 0
        
        # SAC 
        self.__sac = [] # list of steps in SAC (activation concepts)
        
        # objective functions
        self.__J = np.empty(shape=[0]) # collection of first criterion
        self.__deltaA = np.empty(shape=[0]) # collection of second criterion 
                                            #   (differation between A(k) & A(k-1))
        self.__e = 0.001 # tolerance level for second criterion  
        
    #####################################################################
    """ Concept """
    
    def AddADC(self, concept):
        """ It adds a concept to ADC list. ADC is an outpu concept. """
        
        c = self.Concept(concept)
        self.__adc = np.append(self.__adc, c.index)
    
 
    #####################################################################
    """ Learning Parameters """
    
    #----------------------------------------- << gama >> -------
    @property
    def gama(self):
        return self.__gama
    
    @gama.setter
    def gama(self, new_value):
        """ check and set gama """
        
        if self.__gamaType == "constant":
            # gama must be float 
            if type(new_value)==int:
                # convert from int to float:
                new_value = float(new_value)
                
            if type(new_value)==float:
                if 0 <= new_value <=1 :
                    self.__gama = new_value
                    self.__gama = np.array([new_value])
                else:
                    raise Exception('Value Error: The parameter gama must be in [0,1].')
            else:
                raise Exception('Type Error: The parameter gama must be float.')
        else: 
            raise Exception("Access Error: The gama parameter isn't constant")
    #------------------------------------------------------------
    
    #------------------------------------------- << gamaType >> -----------
    @property
    def gamaType(self):
        return self.__gamaType
    
    @gamaType.setter
    def gamaType(self, new_value):
        """ set type of gama parameter """
        
        # gamaType must be "constant" or "variable" 
        if new_value == "constant" or "variable":
            self.__gamaType = new_value
        else:
            raise Exception('Value Error: Value of the gamaType must be "constant" or "variable".')
    #-------------------------------------------------------------------
    
    #----------------------------------------- << eta >> -------
    @property
    def eta(self):
        return self.__eta
    #----------------------------------------------------------
    
    #----------------------------------------- << b1 >> -------
    @property
    def b1(self):
        return self.__b1
    
    @b1.setter
    def b1(self, new_value):
        """ check and set b1 (positive learning factor) """
        
        # b1 must be float 
        if type(new_value)==int:
            # convert from int to float:
            new_value = float(new_value)
            
        if type(new_value)==float:
            if new_value >= 0:
                self.__b1 = new_value
            else:
                raise Exception('Value Error: The parameter b1 must be positive.')
        else:
            raise Exception('Type Error: The parameter b1 must be float.')
    #-----------------------------------------------------------  
    
    #----------------------------------------- << landa1 >> -------
    @property
    def landa1(self):
        return self.__landa1
    
    @landa1.setter
    def landa1(self, new_value):
        """ check and set landa1 (positive learning factor) """
        
        # landa1 must be float 
        if type(new_value)==int:
            # convert from int to float:
            new_value = float(new_value)
            
        if type(new_value)==float:
            if new_value >= 0:
                self.__landa1 = new_value
            else:
                raise Exception('Value Error: The parameter landa1 must be positive.')
        else:
            raise Exception('Type Error: The parameter landa1 must be float.')
    #-----------------------------------------------------------
            
    #----------------------------------------- << b2 >> -------
    @property
    def b2(self):
        return self.__b2
    
    @b2.setter
    def b2(self, new_value):
        """ check and set b2 (positive learning factor) """
        
        # b1 must be float 
        if type(new_value)==int:
            # convert from int to float:
            new_value = float(new_value)
            
        if type(new_value)==float:
            if new_value >= 0:
                self.__b2 = new_value
            else:
                raise Exception('Value Error: The parameter b2 must be positive.')
        else:
            raise Exception('Type Error: The parameter b2 must be float.')
    #-----------------------------------------------------------  
    
    #----------------------------------------- << landa2 >> -------
    @property
    def landa2(self):
        return self.__landa2
    
    @landa2.setter
    def landa2(self, new_value):
        """ check and set landa2 (positive learning factor) """
        
        # landa2 must be float 
        if type(new_value)==int:
            # convert from int to float:
            new_value = float(new_value)
            
        if type(new_value)==float:
            if new_value >= 0:
                self.__landa2 = new_value
            else:
                raise Exception('Value Error: The parameter landa2 must be positive.')
        else:
            raise Exception('Type Error: The parameter landa2 must be float.')
    #-----------------------------------------------------------
    
    def __ParametersCalculation(self):
        """ calculate learning parameters """
        
        # eta calculation: 
        self.__eta = self.__b1 * math.exp(-self.__landa1 * self.__c)
        self.__hist_eta = np.append(self.__hist_eta, self.__eta)
        
        # gama calculation: 
        if self.__gamaType == "variable": 
            self.__gama = self.__b2 * math.exp(-self.__landa2 * self.__c)
            self.__hist_gama = np.append(self.__hist_gama, self.__gama)
    
    
    #####################################################################
    """ SAC """
    #       Sequence of Activation Concepts
    
    def SACAddStep(self, concepts):
        """ add a new step to sequence of activation concepts. """

        # concept must be a list of Concepts
        if type(concepts)== list:
            ok_flag = True
            for c in concepts:
                if type(c) != Concept:
                    ok_flag = False
            if ok_flag:
                self.__sac.append(concepts)
            else: 
                raise Exception('Type Error: The concepts parameter must be a list of Concept class.')
        else:
            raise Exception('Type Error: The concepts parameter must be a list.')

    def SACClear(self):
        """ clear all steps in sequence of activation concepts. """
        
        while len(self.__sac) > 0:
            del self.__sac[0]
        self.__sac = []
        
    def SACFastGenerate(self, sac_type):
        """ generate all steps of SAC \n\n sac_type = 'one-by-one' or 'all' """
        
        self.SACClear()
        if sac_type == 'one-by-one':
            for i in range(len(self._FCM__C)):
                self.__sac.append( [self.Concept(i)] ) 
        elif sac_type == 'all':
            l=[]
            for i in range(len(self._FCM__C)):
                l.append(self.Concept(i))
            self.__sac.append(l)
            self.__sac.append(l)
        else: 
            raise Exception('Value Error: sac_type must be "one-by-one" or "all"')
    
    
    #####################################################################
    """ Objective Functions """
    
    def __CalculateJ(self, A, min_target, max_target):
        # calculate J
        sum = 0
        for i in self.__adc:
            sum = sum + (A[int(i)] - min_target[int(i)]) ** 2 + (A[int(i)] - max_target[int(i)]) ** 2
        J = math.sqrt(sum)
        
        # add to history
        self.__J = np.append(self.__J, J)
       
    def __FirstCriterion(self):
        c = self.__J.shape[0]-1
        if c>1:
            # check criterion
            if self.__J[c-2] > self.__J[c-1] > self.__J[c]:
                return True
        return False
    
    def __SecondCriterion(self, old_A, A):
        count = 0
        sumda=0
        for i in self.__adc:
            deltaA = abs(old_A[int(i)]-A[int(i)])
            sumda = sumda + deltaA
            if deltaA < self.__e:
                count = count+1
        self.__deltaA = np.append(self.__deltaA, sumda/self.__adc.shape[0])
        if count == self.__adc.shape[0]:
            return True
        return False
    
    #----------------------------------------- << epsilon >> -------
    @property
    def epsilon(self):
        return self.__e
    
    @epsilon.setter
    def epsilon(self, new_value):
        """ check and set epsilon """
        
        # epsilon must be float 
        if type(new_value)==int:
            # convert from int to float:
            new_value = float(new_value)
            
        if type(new_value)==float:
            self.__e = new_value
        else:
            raise Exception('Type Error: The parameter epsilon must be float.')
    #-----------------------------------------------------------      
            
    
    
    #####################################################################
    """ Execute """
    def Run(self):
        """ running FCM loop without learning """ 
        super().Run()
        
    def Learn(self, min_target, max_target):
        """ running FCM loop and run learning algorithm (steps 2 .. 7) """
        
        # pointers
        A = self._FCM__A
        W = self._FCM__W
        
        # history for statistic
        self._FCM__hist_A = A.copy()
        
        # construct activated lists for SAC steps
        act_lists = [] 
        for step in range(1,len(self.__sac)):
            act_lists.append(self.__sac[step])
        act_lists.append(self.__sac[0])
        
        # step 1: initialization
        k = 0
        finish = False
        self.__c=0
        par_counter = 0 # parameter update counter (for step 8)
        
        while not(finish):
            # step 2:
            self.__ParametersCalculation()
            c = 1
            par_counter = par_counter + 1 # for step 8
            
            while finish==False and c < self.__M:
                
                old_A = A.copy() # for step 3 and step 6 
                
                # history for statistic
                self._FCM__hist_A = np.vstack((self._FCM__hist_A, A))
                
                # step 3:
                for activated in act_lists:
                    for Ci in activated:
                        k = k+1
                        i = Ci.index
                        temp = A[i] # Ai(k-1)
                        # Eq.5 Ai(k)=
                            # Ci.activationLevel = ... or
                        A[i] = self._FCM__tf.Run(np.dot(A, W[:,i])) 
                        
                        # Eq.15
                            # fined activation concepts for activated Ci
                        for j in range(0, W.shape[0]):
                            if j != i and W[j,i] != 0:
                                # calculate Eq.15
                                W[j,i] = (1 - self.__gama) * W[j,i] + self.__eta * A[j] * (temp - W[j,i] * A[j])
                                
                # step 4:
                if c < self.__M:
                    
                    self.__CalculateJ(A, min_target, max_target)
                    
                    # step 5:
                    
                    if self.__FirstCriterion():
                        # step 6
                       
                        if self.__SecondCriterion(old_A, A):
                            finish = True
                c=c+1
                self.__c = self.__c + 1
                    
#               self.__Monitor(k)
            
            # step 8
            if par_counter == 10: 
                finish = True
                print("\n\n\n\n")
                print("########################  << reconstruct FCM >> !!!!!!!!!!!!!!!!!!!!!!!")    
    
    
    
    ####################################################################
    """ Monitoring """
    
    def Print(self):
        print()
        print()
        print("cycle: ", self.__c)
        print('ADCs: ', end='')
        for i in self.__adc : 
            print(self.Concept(int(i)).name,  end=' - ')
        print()
        
        print('SAC: ')
        for l in self.__sac :
            print('     ', end='')
            for c in l: 
                print(c.name, end=', ')
            print()
        print()
        super().Print()
    
    def __Monitor(self, k):
        print("\n\n-----------------------")
        print("cycle: ", self.__c)
        print(f"parameters:   eta= {self.__eta:11f}    gama= {self.__gama:11f}")
        print("A: ", self._FCM__A)
        print("W:\n", self._FCM__W)
        #input("\n\n press Enter")
    
    def Plot_FirstCriterion(self):
        plt.title('First Criterion')
        plt.plot(range(self.__J.shape[0]), self.__J)
        plt.xlabel('cycles')
        plt.ylabel('J value')
        plt.show()
    
    def Plot_SecondCriterion(self):        
        plt.title('Second Criterion')
        plt.plot(range(self.__deltaA.shape[0]), self.__deltaA)
        plt.xlabel('cycles')
        plt.ylabel('delta A')
        plt.show()
        
    def Plot_Gama(self):        
        plt.title('Gama')
        plt.plot(range(self.__hist_gama.shape[0]), self.__hist_gama)
        plt.show()
        
    def Plot_Eta(self):        
        plt.title('Eta')
        plt.plot(range(self.__hist_eta.shape[0]), self.__hist_eta)
        plt.show()
        