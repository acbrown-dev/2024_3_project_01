from abc import ABC, abstractmethod


class EpochMetric(ABC):
    '''
    We have many metrics that we want to calculate over the course of training. This class ensures we use a common interface for all of them.
    
    '''
    def __init__(self):
        self.history = []

    @property
    @abstractmethod
    def value(self):
        pass

    def update(self, *args, **kwargs):
        self._update(*args, **kwargs)
        self.history.append(self.value)

    @abstractmethod
    def _update(self, *args, **kwargs):
        pass
        
    @abstractmethod
    def is_better_than(self, other_metric):
        pass