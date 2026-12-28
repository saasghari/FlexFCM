import numpy as np

class InferenceRules:
    
    #####################################################################
    """ Initialization """
    
    def __init__(self, fcmObj, selected_rule = ''):
        """ Constructor """
        
        self.__fcmObj = fcmObj
        
        if selected_rule == '' :
            selected_rule = 'kosko'
        self.SetSelectedRule(selected_rule)
            
    
    ####################################################################
    """ Selected rule services """
    
    def GetSelectedRule(self):
        """ get selected inference rule """
        return self.__srn
    
    
    def SetSelectedRule(self, rule_name):
        """ set selected inference rule """
        
        if rule_name.lower() == 'kosko' :
            self.__srn = 'kosko'
            self.__sr = self.Kosko
            self.__fcmObj.SetDefaultSelfAffection(0)
            
        elif rule_name.lower() == 'gs' or 'gands' or 'grounpos and stylios' or 'grounposandstylios' :
            self.__srn = 'gs'
            self.__sr = self.GS
            self.__fcmObj.SetDefaultSelfAffection(1)
        
    selectedRule = property(GetSelectedRule, SetSelectedRule)
    
    def Run(self, A, W, F):
        """ Run selected rule and retuen it's result. """
    
        return self.__sr(A, W, F)
    
    ####################################################################
    """ Rules """

    def Kosko(self, A, W, F):
        """ calculate new activation level based on Kosko inference rule """ 
        return F.Run(np.dot(A,W))
    
    def GS(self, A, W, F):
        """ calculate new activation level based on Groumpos and Stylios inference rule """
        return F.Run(np.dot(A,W))
    
    ####################################################################
    """ Monitoring """
    def Print(self):
        print('Inference Rule:', self.__srn)
        
