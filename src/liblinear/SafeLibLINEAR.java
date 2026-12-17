package liblinear;

import weka.classifiers.functions.LibLINEAR;
import weka.classifiers.rules.ZeroR;
import weka.core.Instance;
import weka.core.Instances;

public class SafeLibLINEAR extends LibLINEAR {

	private static final long serialVersionUID = 1L;

	private ZeroR zeroR = null;

	@Override
	public void buildClassifier(Instances data) throws Exception {

		zeroR = null;

		Instances train = new Instances(data);
		train.deleteWithMissingClass();

		if (train.numInstances() == 0) {
			throw new Exception("Empty training dataset.");
		}

		int numClasses = train.classAttribute().numValues();

		boolean[] observed = new boolean[numClasses];

		int distinctClasses = 0;

		for (int i = 0; i < train.numInstances(); i++) {

			Instance inst = train.instance(i);

			int classValue = (int) inst.classValue();

			if (!observed[classValue]) {
				observed[classValue] = true;
				distinctClasses++;
			}
		}

		if (distinctClasses < 2) {

			zeroR = new ZeroR();
			zeroR.buildClassifier(train);

			System.err.println("SafeLibLINEAR: using ZeroR for label " + train.classAttribute().name());

		} else {

			super.buildClassifier(train);
		}
	}

	@Override
	public double[] distributionForInstance(Instance instance) throws Exception {

		if (zeroR != null) {
			return zeroR.distributionForInstance(instance);
		}

		return super.distributionForInstance(instance);
	}

}
