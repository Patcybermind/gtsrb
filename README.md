## Process:

For the first try, i went with the following architecture:

1. 32 filter 3x3 kernel
2. 2, 2 maxpooling
3. 32 filter 3x3 kernel
4. flatening function
5. 128 fully connected layer
6. 64 fully connected layer
7. NUM_CATEGORIES fully connected layer

all the activation functions are relu except the final one since we want probabilities of each category and we want them to add up to 1.00

I did forget to use dropout and this gave an accuracy of around 96% at the last epoch but dropped back down to around 95 on the test. I think its because of possibly? overfitting.

later i added dropout after the flatening function which helped with overfitting. It was initially set to 0.5 but it seemed to be too much so i set it to 0.3 later.

I then tried generally making the network bigger so it could be more accurate and ended up doing this:

1. 64 filter 3x3 kernel
2. 2, 2 maxpooling
3. 64 filter 3x3 kernel
4. 2, 2 maxpooling
5. flatening function
6. dropout ( 0.3 )
7. 192 fully connected layer
8. 96 fully connected layer
9. NUM_CATEGORIES fully connected layer

i chose 96 and 192 because i was going to go with 128 and 256 but that seemed excessive. and initally i used 64 filters only for the second convo layer but setting the first layer to 64 gave better results and seemed worth the parameter / weight count increase.

at the end i acheived 98% accuracy with 35 epochs which isn't the best but i think its ok.