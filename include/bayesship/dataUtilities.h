#ifndef DATAUTILITIES_H
#define DATAUTILITIES_H
#include <string>
#include <vector>

namespace bayesship{

/*! \file 
 *
 *  # Header file for routines related to data storage, io, writing data to disk, etc
 *
 *
 */


struct dump_file_struct{
	std::string filename;
	bool trimmed;
	bool coldOnly;
	int *fileTrimLengths=NULL;
};

void readCSVFile(std::string filename, double **output, int rows,int cols );
void readCSVFile(std::string filename, double *output);
void readCSVFile(std::string filename, int **output, int rows,int cols );
void readCSVFile(std::string filename, int *output);
void writeCSVFile(std::string filename, double **input, int rows, int cols );
void writeCSVFile(std::string filename, int **input, int rows,int cols );
void writeCSVFile(std::string filename, double *input,int length);
void writeCSVFile(std::string filename, int *input, int length );

/*! \brief Class to hold information about a position in parameter/model space
 *
 * Represents a single link in the (RJ)MCMC chain
 */
class positionInfo{
public:
	/*! Max dimension of the arrays*/
	int dimension;
	/*! Array holding the parameter space coordinates*/
	double *parameters=nullptr;
	/*! Array holding the model information for which parameters are ``on''*/
	int *status=nullptr;
	/*! Model ID to distinguish between perfectly nested models*/
	int modelID=0;
	/*! Function to update all the information for the current instance of positionInfo to a new set of values defined by a separate instance of positionInfo*/
	void updatePosition(positionInfo *newPosition);
	int countActiveDimensions();
	/*! Boolean for RJ or not*/
	bool RJ=false;
	
	positionInfo(int dimension, bool RJ=false)	
	{
		this->dimension = dimension;
		this->RJ = RJ;
		this->parameters = new double[dimension];
		if(RJ){
			this->status = new int[dimension];
		}
		
	}
	~positionInfo(){
		if(parameters){
			delete [] parameters;
			parameters = nullptr;
		}
		if(status){
			delete [] status;
			status = nullptr;
		}
	}
	void setParameter(double val, int id){
		parameters[id] = val;
	}
	double getParameter( int id){
		return parameters[id] ;
	}
};

/*! Class containing all the data about a sampling run 
 *
 * Includes the output chain positions, statistics about the proposal functions, and statistics about swapping
 *
 * Meant to modularize each run of the sampler, so the settings and optimizations persist, but the data isn't overwritten.
 */
class samplerData
{
public:
	int maxDim;
	int ensembleN;
	int ensembleSize;
	int chainN;
	int iterations;
	int proposalFnN;
	bool RJ;
	int *trimLengths=NULL;
	int chunk_steps = 1000;
	double *betas=nullptr;
	double **proposalTimes = nullptr;
	double *likelihoodTimes = nullptr;
	double *priorTimes = nullptr;
	int *likelihoodEvals = nullptr;
	bool calculatedEvidence=false;
	double evidence;
	double evidenceError;
	double *integratedLikelihoods=nullptr;
	/*! Per chain: log likelihood sum and step count that calculateEvidence adds to what is held in memory. Used when a
	 * run resumes and a chain's earlier history is not reloaded (e.g. hot chains with cold-only storage), so the
	 * evidence keeps counting the steps from before the restart. Empty means no offsets.*/
	std::vector<double> evidenceLogLSumOffset;
	std::vector<double> evidenceStepOffset;
	/*! Rows allocated for each chain -- shape [chainN]. Chains can differ: hot chains that only keep a recent window
	 * of their history (keepRecentHistory) are smaller than the stored chains. iterations is the largest of these.*/
	std::vector<int> chainCapacity;
	//int *chain_lengths=NULL;


	/*! All positions for sampler (ptrs) -- shape [chainN][iterations]*/
	positionInfo ***positions=nullptr;
	/*! Array storing the current position for each sampler in the positions array -- shape [chainN]*/
	int *currentStepID =nullptr;
	/*! Array containing all the likelihood values for each position in positions -- shape [chainN][iterations]*/
	double **likelihoodVals=nullptr;
	/*! Array containing all the prior values for each position in positions -- shape [chainN][iterations]*/
	double **priorVals=nullptr;
	/*! Array counting the rejected number of steps for each proposal type for each chain -- shape [chainN][proposalFnN]*/
	int **rejectN=nullptr;
	/*! Array counting the successful number of steps for each proposal type for each chain -- shape [chainN][proposalFnN]*/
	int **successN=nullptr;
	/*! Array counting the failed number of swaps between chains-- shape [chainN][chainN]*/
	int **swapRejects=nullptr;
	/*! Array counting the successful number of swaps between chains-- shape [chainN][chainN]*/
	int **swapAccepts=nullptr;

	/*! Array containing autocorrelation lengths for each chain and dimension -- shape [chainN][dimension]*/
	int **acs=nullptr;
	/*! Array containing max autocorrelation lengths for each chain (maxed over dimension) -- shape [chainN]*/
	int *maxACs = nullptr;

	samplerData(int maxDim, int ensembleN, int ensembleSize, int iterations, int proposalFnN,bool RJ ,double *betas);
	~samplerData();
	void writeStatFile(std::string filename);
	void updateACs(int threads);
	int countIndependentSamples();
	void extendSize(int additionalIterations);
	/*! Add rows to one chain's storage (existing rows are moved, not copied)*/
	void extendChain(int chain, int additionalIterations);
	/*! Drop all but the last keep rows of a chain (the current position included). The dropped rows' log likelihoods
	 * go into the evidence offsets, so calculateEvidence is unchanged, and the chain's storage shrinks to keep rows.*/
	void keepRecentHistory(int chain, int keep);
	/*! Steps of this chain that calculateEvidence counts but that are not held in memory (dropped by keepRecentHistory,
	 * or taken before a resume that did not reload them). currentStepID + this is the chain's step count in the run.*/
	int rowsNotInMemory(int chain) const;

	/*! \name Thinned history archive (hot chains, see bayesshipSampler::hotChainArchiveSize)
	 * A thinned copy of a chain's whole sampling history: every archiveStride-th step (counted from the start of
	 * sampling, as rowsNotInMemory + row), with the stride doubled and every other row dropped whenever the archive
	 * reaches its size limit. It therefore always holds between half and all of the limit, spread evenly over the
	 * run, and changes by a vanishing fraction per batch. Empty vectors mean no archive.*/
	///@{
	/*! Copies of the archived positions -- shape [chainN][rows]*/
	std::vector<std::vector<positionInfo*>> archivePositions;
	/*! Run step of each archived row -- shape [chainN][rows]*/
	std::vector<std::vector<long long>> archiveSteps;
	/*! Current thinning stride of each chain*/
	std::vector<long long> archiveStride;
	/*! First run step of each chain not yet considered for the archive*/
	std::vector<long long> archiveNextStep;
	/*! Incremented whenever a chain's archive changes (lets proposals refit only when needed)*/
	std::vector<long long> archiveVersion;
	/*! Add the steps [archiveNextStep, rowsNotInMemory + currentStepID) of a chain to its archive (the current
	 * position is counted with the next batch, as in calculateEvidence), thinning to at most maxRows rows*/
	void updateArchive(int chain, int maxRows);
	/*! Rows in a chain's archive (0 if there is none)*/
	int archiveRows(int chain) const;
	/*! Write the archives of chains [firstChain, chainN) (positions and run steps) to filename. Returns 0 on success.*/
	int write_hot_archive(int firstChain, std::string filename);
	/*! Read a file written by write_hot_archive; stride and next step come from the checkpoint and are set by the
	 * caller. Returns 0 on success.*/
	int read_hot_archive(int firstChain, std::string filename);
	///@}

	double *** convertToPrimitivePointer();
	void deallocatePrimitivePointer(double ***newPointer);
	int create_data_dump(bool cold_only,bool trim,std::string filename);
	int append_to_data_dump(std::string filename);
	/*! Write only the steps [startSteps[chain], currentStepID[chain]) of each stored chain to a standalone file (one "batch" of a run). startSteps has length chainN. Returns 0 on success.*/
	int write_batch_dump(bool cold_only, const std::vector<int> &startSteps, std::string filename);
	/*! Read a file written by write_batch_dump back into this object: the rows of each stored chain are placed at positions[chain][nextRow[chain] ...], and nextRow is advanced. Capacity must already exist (see extendSize). Returns 0 on success.*/
	int read_batch_dump(bool cold_only, std::string filename, std::vector<int> &nextRow);
	/*! WINDOW-LEGACY (see docs/hot_chain_history.md)
	 * Write the last (up to) rows steps before the current position of chains [firstChain, chainN) to filename, one
	 * dataset per chain. Returns 0 on success.*/
	int write_history_window(int firstChain, int rows, std::string filename);
	/*! WINDOW-LEGACY (see docs/hot_chain_history.md)
	 * Read a file written by write_history_window into a freshly started samplerData: for each chain in it, the
	 * position at index 0 (the restart point) moves behind the window, which fills rows 0 .. L-1. Returns 0 on success.*/
	int read_history_window(int firstChain, std::string filename);
	void set_trim(int trim);
	void updateBetas(double *betas);
	void calculateEvidence();

private:
	int *file_trim_lengths =NULL;
	bool trimmed_file=false;
	std::vector<dump_file_struct *> dump_files;
	std::vector<std::string> dump_file_names;
};
}
#endif
