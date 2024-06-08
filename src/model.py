"""
File contains the History-Dependent Prandtl-Ishlinskii Quasi-Static Hysteresis Model.

Source: https://github.com/moetomg/HDPI
"""

import torch 
import torch.nn as nn
    
class SrLayer():
    """
    Stop opertor neuron layer.
    
    Attributes:
        operator_thre (torch.Tensor): The threshold of stop operators.  
    """

    def __init__(self, operator_size):
        """
        Initialize the SrLayer with given size for the number of operator.
        
        Args:
            operator_size (int): The number of stop operator.
        """
        self.operator_thre = torch.pow(torch.arange(1, operator_size+1, dtype=torch.float)/operator_size, torch.tensor(3.0)).view(1,-1)*1
    
    
    def __call__(self, dB, Sr):
        """
        Define the foward pass of the SrLayer.
        
        Args:
            dB (torch.Tensor): The flux density change of the material. 
            Sr (torch.Tensor): The previous state of stop operators. 
            
        Returns:
            torch.Tensor: The current state of stop operators.
        """
        # Hidden state 
        hidden = (dB + Sr) / self.operator_thre.to(dB.device)
        
        # Pass the hidden state to update operators
        output = self.sslu(hidden) * self.operator_thre.to(dB.device)
        return output.float()
    
    def sslu(self, x):
        """
        Hardsimoid-like or symmetric saturated linear unit definition
        
        Args:
            x (torch.Tensor): The previous hidden state of the stop operators. 
            
        Returns:
            torch.Tensor: The current hidden state of the stop operators. 
        """
        # Generate a tensor where all elements are one
        a = torch.ones_like(x)
        return torch.max(-a, torch.min(a, x))

class HDPI(nn.Module):
    """
    History-Dependent Prandtl-Ishlinskii (HDPI) model for core loss and magnetization process prediction.
    
    Attributes:
        sr_layer (nn.Module): The layer of classical stop operators. 
        weight (nn.Parameters): The layer weights of the irreversible subnetwork.
        rev_layer (nn.Linear): The layer of reversible subnetwork. 
        fo (nn.Linear): The output layer. 

    Function:
        foward: foward pass 
    """

    def __init__(self, operator_size):
        """
        History-Dependent Prandtl-Ishlinskii (HDPI) model for core loss and magnetization process prediction.
        
        Args:
            operator_size (int): The number of operators/neurons. 
        """
        super().__init__() 

        # Irreversible Subnetwork
        self.sr_layer = SrLayer(operator_size)
        self.weight1 = nn.Parameter(torch.rand(1, operator_size))   
        self.weight2 = nn.Parameter(torch.rand(1, operator_size))         
        self.weight3 = nn.Parameter(torch.rand(1, operator_size))    
        self.weight4 = nn.Parameter(torch.rand(1, operator_size))   
        self.weight5 = nn.Parameter(torch.rand(1, operator_size))  
        self.weight6 = nn.Parameter(torch.rand(1, operator_size))  
        
        # Reversible Subnetwork
        self.rev_layer1 = nn.Linear(2, 5)  
        self.rev_layer2 = nn.Linear(5, 5)   
        self.rev_layer3 = nn.Linear(5, operator_size)
        
        # Ouput layer 
        self.fo = nn.utils.parametrizations.weight_norm(nn.Linear(operator_size, 1, bias=False), name='weight')

    def forward(self, x, Sr = None, steady_state = True):
        """
        Define the forward pass of the model.

        Args:
            x (torch.Tensor): Input tensor (B, dB) with shape (batch_size, seq_size, 2).
            Sr (torch.Tensor): Initial classical operators' state (B) with shape (batch_size, operator_size).
            steady_state (bool): Tell whether predict a H sequence or a H point.
            
        Returns:
            torch.Tensor: Output tensor (H) with shape (batch_size, seq_size, 1).
        """
        # Define the size of the input sequence 
        batch_size = x.size(0)
        seq_size = x.size(1)
        
        # Define the magnetization moving direction 
        dir = (x[:,:,1:2]+1e-16)/abs(x[:,:,1:2]+1e-16) 
        
        # Define the hidden variables - The first moment of simulation must ensure that Sr is not none 
        if Sr is not None:
            # Define the previous classical operators' state
            self.Sr = Sr

            # Define the memory stack 
            self.Sr_max = self.Sr
            self.Sr_min = self.Sr 
            
            # Define the previous H
            self.H_prev = torch.zeros(batch_size, 1).to(x.device)
               
            # Define the difference between the previous moment H and the previous inflection point H
            self.dHn = torch.zeros(batch_size, 1).to(x.device)
            
            # Define the RNN memory state
            self.h = torch.zeros(batch_size, Sr.size(1)).to(x.device)
        
        # Iterate through the time steps
        for t in range(seq_size):      
            # 1. Compute the operators of the last reversal point (Hn, Bn)
            Sn = self.Sr_min * ((1 + dir[:, t, :]) / 2) + self.Sr_max * ((1 - dir[:, t, :]) / 2)                          
                           
            # 2. Irreversible subnetwork 
            self.Sr = self.sr_layer(x[:, t, 1:2], self.Sr)      
            irrev_layer1_out = torch.tanh(self.Sr * self.weight1 + \
                torch.tanh(Sn * self.weight2 + self.dHn * self.weight3))
            irrev_layer2_out = torch.tanh(self.h * self.weight4 + x[:,t,0:1] * self.weight5)
            self.h = torch.tanh(irrev_layer1_out + irrev_layer2_out) + self.H_prev * self.weight6
            
            # 3. Reversible subnetwork
            rev_layer1_out = torch.tanh(self.rev_layer1(torch.cat((x[:, t, 0:1],\
                1 / (x[:, t, 0:1] + 1e-16)), dim=1)))
            rev_layer2_out = torch.tanh(self.rev_layer2(rev_layer1_out))
            H_rev = torch.tanh(self.rev_layer3(rev_layer2_out)) 

            # 4. Modified operator 
            Sr_hat = H_rev + self.h

            # 5. H prediction
            self.dHn = (1 - abs(x[:, t, 2:3]))*(self.dHn + (self.fo(Sr_hat) - self.H_prev))
            self.H_prev = self.fo(Sr_hat)

            # 6. Update results 
            if t==0:
                output = self.H_prev
            else:
                output = torch.cat((output, self.H_prev),dim=1)
              
            # 7. Update memory stack       
            self.Sr_max = self.Sr_max * (1 - (1 + dir[:, t, :]) * x[:, t, 2:3] / 2) \
                + self.Sr * x[:, t, 2:3] * ((1 + dir[: ,t ,:]) / 2)
            self.Sr_min = self.Sr_min * (1 + (1 - dir[:, t, :]) * x[:, t, 2:3] / 2) \
                - self.Sr * x[:, t, 2:3] * ((1 - dir[:, t, :]) / 2)
        return (output).view(batch_size,seq_size,-1)
