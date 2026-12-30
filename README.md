# AI-NCAAB-Predictor

This is just something I've been working on. its not exactly polished and it served more as a learning project than anything to really use. Id like to say if you find this interesting everything I learned is from Andrej Karpathy's YouTube series on transformers and LLM's, and random Google searches which I Frankensteined together to create this. 

##What Each Part Does##
__init__ - This is where the architecture is created as well as the weights and layers. 

encode - Turns each teams last 30 games into a single summary it ads each games position and uses the first attention layer to compare the games to each other. 

forward - Makes the prediction uses the second attention layer to compare all the teams playing that day and then uses the skip connection to add a score for each team

This is a pretty simple one, sub 20k params, I don't think making it bigger will make it better as these things are only as good as the features given to them, but if you have some features you want to try please do. Id like to see what someone who knows what they are doing can do with this.

##Results##

Trained on the 2011-12 season through 2024-25, and tested on 2025-26.
| | All Games (Around 5,750) | 4,098 games with Polymarket Prices an hour before tipoff|
|---|---|---|
| LeAI | 0.523 | 0.558 |
| My Monte Carlo (v4) | 0.526 | 0.562 |
| The Opposition (Polymarket) | | **0.552**|

