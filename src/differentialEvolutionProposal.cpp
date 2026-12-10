#include "bayesship/proposalFunctions.h"
#include "bayesship/utilities.h"
#include <gsl/gsl_randist.h>

/*! \file 
 *
 * # Source file for the differential evolution  proposal template
 */

namespace bayesship{
differentialEvolutionProposal::differentialEvolutionProposal(bayesshipSampler *sampler)
{
	this->sampler = sampler;
}

void differentialEvolutionProposal::propose(positionInfo *currentPosition, positionInfo *proposedPosition, int chainID,int stepID,double *MHRatioModifications)
{
	proposedPosition->updatePosition(currentPosition);

	positionInfo *historyPosition1=nullptr;
	positionInfo *historyPosition2=nullptr;
	int internalDim = sampler->maxDim;
	if(sampler->RJ && sampler->minDim !=0 ){
		internalDim = sampler->minDim;
	}
	else if(sampler->RJ){
		std::cout<<"DIFFERENTIAL EVOLUTION DOESN'T WORK WITH RJ YET"<<std::endl;
		return;
	}
	/*The pool (archive, or history in memory plus burn-in) is chosen in bayesshipSampler::drawHistoryPair*/
	if(!sampler->drawHistoryPair(chainID, &historyPosition1, &historyPosition2)){
		return;
	}

	//double stepWidth = 1;
	double  alpha = gsl_rng_uniform(sampler->rvec[chainID]);
	double gamma = 1;
	if( alpha < .9){
		gamma = gsl_ran_gaussian(sampler->rvec[chainID],2.38/std::sqrt(2.*internalDim));
	}
	for(int i = 0 ; i<internalDim; i++){
		proposedPosition->parameters[i] +=
			gamma*(historyPosition1->parameters[i]-historyPosition2->parameters[i]);
	}

}


}
