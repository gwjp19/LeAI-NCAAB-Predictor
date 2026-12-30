# AI-NCAAB-Predictor

This is just something I've been working on. It's not exactly polished and it served more as a learning project than anything to really use. I'd like to say if you find this interesting everything I learned is from Andrej Karpathy's YouTube series on transformers and LLMs, and random Google searches which I Frankensteined together to create this. 

## What Each Part Does
'__init__' - This is where the architecture is created as well as the weights and layers. 

encode - Turns each team's last 30 games into a single summary it adds each game's position and uses the first attention layer to compare the games to each other. 

forward - Makes the prediction, using the second attention layer to compare all the teams playing that day and then adding the skip connection to get one score for each team

This is a pretty simple one, around 21k params, I don't think making it bigger will make it better as these things are only as good as the features given to them. But if you have some features you want to try please do. I'd like to see what someone who knows what they are doing can do with this.

## Results

Trained on the 2011-12 season through 2024-25, and tested on 2025-26.

| | All Games (Around 5,750) | 4,098 games with Polymarket Prices an hour before tipoff|
|---|---|---|
| LeAI | 0.523 | 0.558 |
| My Monte Carlo (v4) | 0.526 | 0.562 |
| The Opposition (Polymarket) | | **0.552**|

There should be an asterisk here. I had Claude create a logistic regression using the stats the transformer does and it got a 0.524, not even using all the stats just the team ratings, players out and home court which is basically the exact same as a transformer, so its not really necessary tbh (but thats known for things like this)

Also it doesn't make money, but the prices do move towards the transformer, about 2 cents by game time so it knows something.

## AI Help 
I designed and coded the transformer myself, however I used AI for the testing and database creation

